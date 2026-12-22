# Universal bounds on the minimum size of a NO certificate

[Accuracy limits of failure parities](overlap_accuracy.md) · [Construction](overlap_accuracy.py) · [Checks](overlap_accuracy_checks.py)

[Generator](universal_terms.py) · [Overlap conversion](overlap_correction.py) · [Checks](universal_terms_checks.py) · [Earlier parity lower bound](parity_cost.md)

**Research draft.** The polynomial question is open. We obtain bounds directly on the minimum number of terms in the original unrestricted model. The upper bound gives a deterministic algorithm on every input. Its recurrence has an exponential barrier even if one allows arbitrary block sizes. A separate equivalence isolates the cost of correcting overlaps and quantifies the accuracy needed from such a correction.

## 1. What is minimized

An input $I$ lists $n$ binary variables and $m$ failures $g_i=A_iB_i$, with affine binary factors that may be constant. Call $I$ impossible if their supports cover the cube. Let $s(I)$ be the minimum length of a sum

$$
F=\sum_{j=1}^s a_j g_{i_j}\mathbf1_{H_j}(-1)^{Q_j},
\qquad \sum_x(1-F(x))^2<1,
$$

where the $H_j$ are arbitrary binary affine flats, the $Q_j$ are binary quadratics and coefficients are rational. All errors and sums outside the binary formulas use ordinary arithmetic. Define $S(n)$ as the maximum of $s(I)$ over impossible inputs on $n$ bits. Real coefficients give the same minimum by rational approximation or the [exact normal equations](rank_bridge.md). Neither bit precision nor overlap is restricted.

**Theorem.** For every $n\ge0$,

$$
\boxed{\left\lfloor (n+2)^2/4\right\rfloor\ \le S(n)\le\
\min\{2^n,\ 5\rho^n-2\},\qquad 1.5976<\rho<1.5977,}
$$

where $\rho$ is the unique real root above one of

$$
\rho^8=\rho^4+7\rho^3+4\rho+1.
$$

The upper bound even gives a disjoint exact certificate with unit coefficients and zero phases. The lower bound applies to arbitrary signed overlaps and the permitted error. These are bounds on the worst-case minimum, not a determination of its growth rate. No optimality or priority claim is intended.

**Why $n$ suffices.** Duplicate checks cannot help the minimum. More strongly, keep an inclusion-minimal subcover for an extremal input. Removing checks can only increase the minimum. In a minimal cover each check has a private point where only that check fails. Evaluation on these points proves linear independence of the binary polynomials $g_i$ over $\mathbb F_2$. Their degree is at most two, so

$$
m\le 1+n+\binom n2 .
$$

This proves that polynomial growth of $S(n)$ is equivalent to a polynomial bound in the explicit input size with $n$ declared bits. No efficient method for finding private points is assumed. An algorithm needing just a smaller cover can keep a binary linear basis of the input polynomials, since it has the same common zeros.

### Lower bound

Let $a+b=n+2$ with $a,b$ as equal as possible. In the first $a-1$ free bits write a list $u$ of those bits followed by one XOR their sum. Likewise make a list $v$ on the remaining $b-1$ bits. Use every product $u_i v_j$. Each list has odd Hamming weight, so the number of failed checks is odd everywhere. For each pair $(i,j)$ choose the two unit vectors at $i,j$ as the respective lists. They are realizable, and only that pair fails. A certificate omitting that check gives error at least one on its private point, whatever the other phases or coefficients. Thus $ab$ terms are necessary. They suffice as well, using the [running quadratic signs](parity_cost.md#2-a-construction-that-beats-the-parity-count-exactly) in any order on these checks. This witness to the lower bound does not constrain other inputs from above.

## 2. Constructive upper bound for every input

Work inside a current affine region with $r$ free bits. Use the [earlier plane packing](nonlinear.md) to scan for up to four checks whose eight factor linear parts increase rank by two per check, modulo the region equations and earlier choices. The constants do not affect this rank test. With $p$ selected checks their factor values define a surjective affine map onto $2p$ bits with equal-dimensional fibers.

**Cover the failed part.** Charge every assignment failing a selected check to its first such check. Each earlier pair survived either with first factor zero or with first factor one and second zero. These two affine cases are disjoint. The named failure already enforces both of its factors being one. Thus $2^p-1$ terms cover the failed part exactly, including the current region in their supports.

**If the scan ends with $p<4$**, fix each of the $3^p$ surviving tuples. Every skipped check becomes affine because its two linear parts are dependent modulo the fixed equations. A binary product with dependent linear parts reduces to a constant or an affine bit. In dimension $r-2p$, take the first nonzero failure, output its failed part, and impose that it passed. A nonconstant test reduces dimension by one and a constant one ends the cell. If all remaining tests vanish we have a witness. On an impossible system each cell therefore needs at most $r-2p+1$ pieces. The whole terminal bound is

$$
2^p-1+3^p(r-2p+1).
$$

**If the scan reaches four**, encode a passing pair by $0=(0,0)$, $1=(1,0)$ or $2=(0,1)$. The following partition of the 81 passing words is the only finite ingredient. Each row denotes a single binary affine flat in the eight factor bits.

| Dimension | Words |
|---|---|
| 4 | All sixteen strings in $\{0,1\}^4$ |
| 3 | 0002 0022 0202 0222 1002 1022 1202 1222 |
| 3 | 0012 0020 0112 0120 2012 2020 2112 2120 |
| 3 | 0200 0201 0220 0221 2200 2201 2220 2221 |
| 3 | 0121 0122 0211 0212 1121 1122 1211 1212 |
| 3 | 2001 2002 2021 2022 2101 2102 2121 2122 |
| 3 | 1020 1021 1220 1221 2010 2011 2210 2211 |
| 3 | 1102 1112 1200 1210 2100 2110 2202 2212 |
| 1 | 0021 0102 |
| 1 | 0210 1012 |
| 1 | 1120 1201 |
| 1 | 2000 2111 |
| 0 | 2222 |

To verify the table, subtract the first word of each row by binary XOR on the encoded pairs. In each row the resulting vectors form a subspace of the indicated dimension. The rows are disjoint and contain $16+7\cdot8+4\cdot2+1=81$ words. The [finite check](universal_terms_checks.py) derives equations for each row and independently checks membership on every eight-bit word. Inverse images under the surjective factor map are affine with exactly the same codimensions. A single verified table therefore applies at every recursive node, in every ambient dimension. No structure in the remaining checks is assumed.

The nonterminal cost is bounded by

$$
15+T(r-4)+7T(r-5)+4T(r-7)+T(r-8),
$$

where $T$ bounds the constructed list. This is a construction bound, so it bounds the minimum from above. Every positive-dimensional branch shrinks the free dimension. All produced pieces are disjoint and nonempty. Hence at most $2^r$ terms are possible.

**Induction.** Use $T(r)\le 5\rho^r-2$. At a recursive node the 13 child constants contribute $-26$, more than enough to pay 15, and the powers sum to $5\rho^r$. For $0\le r<8$, $2^r+2\le5(1.5976)^r$ by direct substitution. For $r\ge8$ the terminal expression is at most $13+27(r-5)$, increasing by 27 per dimension. The desired inequality holds at eight and the exponential grows by more than 27 thereafter. Substituting the rational endpoints in $\rho^{-4}+7\rho^{-5}+4\rho^{-7}+\rho^{-8}$ gives values respectively above and below one. Strict decrease proves uniqueness.

With one pair at a time, the two passing cases instead give reductions of one and two, with base $(1+\sqrt5)/2$. The earlier [all-tuples traversal](total_work.md) paid $3^p$ across a maximal packing of $p$ pairs. The new bound is in free dimension, and $3^p$ may still be preferable on a particular input. Every operation per node, including writing a term in original coordinates, costs polynomial time. The same recursion can stop at a satisfying assignment, so total construction or decision time is $O(\rho^n\,\mathrm{poly}(n,m))$ even on satisfiable inputs. The original generic Gram verifier is a separate polynomial in the list length. The generator needs no Gram matrix.

## 3. Why optimizing the table cannot prove a polynomial bound

Here is the precise class of arguments covered. Choose any $k$ independent pairs, cover the passing region by affine pieces contained in it, and **charge the full dimension-based induction bound independently for every piece**. Overlaps, phases and arbitrary weights on the pieces are allowed. A point in no piece has unit error, so the geometric cover requirement persists. The argument does not cover identities allowed to spill outside the passing region and cancel later, or global computation shared across children.

First consider pieces in the $2k$ factor bits, pulled back to dimension $r$. Their projection on each pair is an affine subset of three allowed words, hence has at most two points. Each piece has dimension $d_i\le k$ in the factor bits, and $\sum_i 2^{d_i}\ge 3^k$. An exponential test bound with base $1\le z<2$ pays the following fraction of its parent just for the children.

$$
\sum_i z^{d_i-2k}
\ \ge\ z^{-2k}(z/2)^k\sum_i2^{d_i}
\ \ge\ (3/(2z))^k .
$$

Even cutting extra free coordinates cannot improve this bound. In the entire region each piece has dimension $e_i\le r-k$ and $\sum_i 2^{e_i}\ge 3^k2^{r-2k}$. Substitute these in $\sum_i z^{e_i-r}$ to obtain the same inequality. Thus any base below $1.5$ already fails on a single step.

A polynomial charge $(r+1)^C$ fails too. For fixed $C\ge0$, the minimum of $(e+1)^C/2^e$ over $0\le e\le r-k$ occurs at an endpoint by log concavity, and at $r-k$ for all large $r$ since $k\le r/2$. The total polynomial charge relative to its parent is therefore at least

$$
(3/2)^k\left(\frac{r-k+1}{r+1}\right)^C .
$$

This exceeds one uniformly for large $r$ and $1\le k\le r/2$. For growing $k$ the second factor is at least $2^{-C}$, and for bounded $k$ it approaches one. This is a limitation on the induction. It is **not** an exponential lower bound on $S(n)$.

## 4. A different universal formulation for the unrestricted minimum

Write $V=\sum_i g_i$ in ordinary integers. On an impossible system the naive sum $V$ already equals one wherever just one check fails. Define $p(I)$ to be the minimum number of terms needed to approximate $V-1$ within squared error strictly below one, each of the form

$$
b\, g_i g_j\mathbf1_H(-1)^Q,\qquad i\ne j .
$$

The supports may specify additional affine equations. Every term vanishes wherever fewer than two checks fail. For impossible inputs the following inequalities hold **per input**:

$$
s(I)\le m+p(I),\qquad
p(I)\le (m-1)(s(I)+s(I)^2)+(m-1)^2 .
$$

The first follows by subtracting the correction from $V$, absorbing the second check into the support. For the reverse take $F$ with $s=s(I)$ terms and $R=1-F$. Start with

$$
C=(V-1)(2F-F^2)=(V-1)(1-R^2).
$$

When multiplying any term attached to $g_j$ by $V-1$, its own check cancels since $g_j^2=g_j$. Only $g_i g_j$ with $i\ne j$ remain. In a product of two terms the other named check can be folded into the support. The product of two signs is another quadratic sign. This uses at most $(m-1)(s+s^2)$ pair terms.

For $m=1$ the correction is empty. Otherwise correct individually every point with at least two failures and $|R|\ge1/(m-1)$. There are fewer than $(m-1)^2$ such points by total error. Use one singleton supported on any two of its failures, with coefficient $(V-1)R^2$. Everywhere else the remaining squared error is $(V-1)^2R^4\le R^2$. This proves the second bound even for an inexact certificate.

The conversion is polynomial in the original list size. To locate these exceptional points, split by bits and keep precisely the prefixes whose total squared residual with fixed coefficients is at least $1/(m-1)^2$. There are fewer than $(m-1)^2$ per level. The original [quadratic-sum computation](rank_bridge.py) evaluates each restricted cost. See [overlap_correction.py](overlap_correction.py).

### A weaker accuracy target that still suffices

A polynomial bound on $S(n)$ is equivalent to the following uniform existence assertion. On every impossible input with $n$ explicit bits there is a polynomial-size pair correction with

$$
2^{-n}\sum_x|V(x)-1-C(x)|^2\le2^{-\sqrt n}.
$$

In the forward direction use the per-input conversion, since $2^{-n}\le 2^{-\sqrt n}$. For the reverse pad an $n$-bit input to $N=(n+1)^2$ explicitly declared bits with unused coordinates. Apply the hypothesis there. Some slice fixing all extra bits has mean squared error at most $2^{-\sqrt N}$. On the original bits its total squared error is at most $2^n2^{-(n+1)}=1/2$. Restrict all terms to that slice and subtract from $V$. As before, pass to a small input basis first if needed to bound $m$ in terms of $n$. This is a polynomial-size ordinary NO certificate.

The [slice procedure](overlap_correction.py) can find such a list given the padded one by passing to the ordinary fit and retaining the cheaper half after refitting at each bit. More generally $2^{-n^\epsilon}$ for any fixed $\epsilon>0$ works with polynomial padding. An inverse-polynomial mean error would require exponential padding under this argument. No such universal stretched-exponential approximation has been constructed here.

## 5. Verification and status

From `research/bqp-cancellation-geometry` run `python -B -m sudoku.universal_terms_checks`. Tests cover all eight-bit factor words, the root and induction constants, 128 elementary inputs, 150 mixed systems, one- and two-block recursion, the lower-bound witnesses through nine bits, pair corrections with nonzero error, threshold equality and padded slice recovery. The original verifier independently checks selected emitted lists. No changes to the frozen solver are required.

The polynomial gap remains. The [known-solution equivalence](rational_transfer.md) still makes a polynomial existence proof sufficient for NP = coNP. A polynomial construction would give P = NP. The present exponential upper bound and the barrier for its proof method imply neither conclusion.
