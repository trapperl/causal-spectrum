# Which fitted lists can greedy selection reach?

[Greedy histories at large rank and a limit of rank estimates](greedy_history.md) · [Checks](greedy_history_checks.py)

[Previous progress question](merge_cost.md#5-a-quantitative-next-test-in-the-original-representation) · [Checks](greedy_reach_checks.py) · [Certificate model](universal_terms.md)

**Research draft.** The progress question for the actual greedy trajectory remains open. We prove a necessary condition on every greedy prefix and disprove the proposed bound for arbitrary refitted lists. The second result applies even when the columns already chosen are linearly independent and the new column may be any legal signed flat. The same inputs take exactly two steps from the empty list. This distinction matters for the universal proof.

## 1. The precise claim being tested

A legal column is a quadratic sign restricted to an affine flat contained in the support of some failure $g_i=A_iB_i$, where the two factors are binary affine forms. A list of failures covers the cube on an impossible input. Use unnormalized Euclidean norms. For the orthogonal projector $P$ onto the span of $s$ chosen columns, write

$$
r=(I-P)1,\quad U=\|r\|^2,\quad
\gamma(P)=\max_{\phi}\frac{|\langle r,\phi\rangle|^2}
{U\|(I-P)\phi\|^2}.
$$

Only legal columns outside the span enter the maximum. The ratio is the fractional drop in $U$ when one column is added and all coefficients are refitted. Singletons are legal on a cover, so for $U>0$ some choice has positive drop. These scores can be evaluated using [exact rational fits](rank_bridge.md).

The proposed sufficient condition for a polynomial certificate bound is $\gamma(P)\ge1/[K(n,m)(s+1)^{1-\delta}]$ with a polynomial $K$ and constant $0<\delta\le1$, whenever $U\ge1$ **along the path starting empty and choosing a maximizer**. A proof for every refitted list would imply it. We show that stronger assertion is false.

## 2. An invariant of actual greedy runs

**Proposition.** Suppose the current columns and the proposed failure $g_i$ depend only on a common set of linear coordinates. Any globally maximizing column attached to $g_i$ depends only on those coordinates, provided the best drop is positive. This holds for every tie rule.

**Proof.** Complete the independent coordinates to $(y,z)$, with all current columns and $g_i$ depending only on $y$. Write a maximizing column as $\phi(y,z)$. Its slice $\phi(y,a)$ extended constantly over $z$ is legal for each $a$, because restriction and pullback preserve the allowed degree and affine support. The best new fit is $f(y)+c\phi(y,z)$ for some old-span vector $f$ and $c\ne0$.

Let $\bar\phi(y)$ be the average over $z$. In this dictionary $\bar\phi$ is zero or a scalar multiple of a legal column. Eliminate one $z$ bit at a time. If it occurs in a support equation, solve the equation, substitute the affine answer, and multiply by $1/2$. Otherwise write the sign polynomial as $Q_0+z_j\ell$ with $\ell$ affine. Averaging imposes the extra equation $\ell=0$ and leaves the sign $\chi_{Q_0}$. The failure is unchanged throughout. Thus $f+c\bar\phi$ is an allowed fit, possibly using only the old span. By orthogonality of averaging, its squared error is smaller by $c^2\|\phi-\bar\phi\|^2$. Maximality forces equality of $\phi$ and its average. $\square$

Consequently after choosing failures indexed by $i_1,\ldots,i_s$, all selected columns depend only on the span of the linear parts of those checks' factors. Write $d_s$ for this rank, at most $\min(n,2s)$. There is a direct progress guarantee

$$
\boxed{\gamma(P)\ge2^{-d_s}/m.}
$$

Indeed some $g_i$ captures at least $U/m$ of the squared residual. Partition its support by the $2^{d_s}$ coordinate values. The residual is constant on each resulting affine flat. Use the indicator of a cell with greatest residual energy. Before refitting, subtracting its constant residual already recovers at least $U/(m2^{d_s})$. This is polynomial progress when $d_s=O(\log(n+m))$. The estimate alone is exponentially small at large rank.

## 3. A counterexample to the stronger assertion

**Theorem.** For arbitrarily large $n$ there are six failures on $n$ bits and an independent list of $s=\Theta(2^n)$ legal columns with
$$
1<U\le4,\qquad \gamma(P)=O(n^4/s).
$$
For fixed $\delta>0$ this is smaller than $1/[K(n,6)(s+1)^{1-\delta}]$ for every fixed positive polynomial $K$ once $n$ is sufficiently large. Nevertheless every greedy run on this input terminates after two steps.

### The six failures

Use a two-bit category in $\{0,1,2,3\}$. For each unordered pair of categories take the indicator of that pair. Every pair is an affine line in two bits, so this is a legal affine failure with the other factor one. It is independent of all remaining coordinates. Any two points are a legal affine line in the full cube, since their categories belong to some pair.

Initially the error drop of a column is at most its support size by Cauchy–Schwarz. Equality at the maximum requires a constant sign on a whole half cube. The complementary pair is also a failure and finishes the fit. The slow states below have many more columns and cannot be reached by this rule.

### A small block with a prescribed normal vector

Take $k\ge1$, $L=2^k$, $M$ the smallest power of two at least $4(k+1)$ and $B=16L^2$. Points consist of a block index from $B$ choices, a category, and an address from $M$ choices. Hence $2^n=4MB$ and $M=O(n)$. All coordinates use binary labels.

In each block independently choose a uniform permutation $(p,q,t)$ of categories $0,1,2$, a uniform address shift $a$ by XOR, and a fair bit $e$. For unshifted address $4j+u$ write $(j,u)$, with $u=0,1,2,3$. Apply the same shift to every address in the block. In category $p$ put the following entries in a vector $w$.

* For $0\le j\le k$ set entries $(j,0)$ and $(j,d_j)$ to $2^j$, where $d_j$ alternates between one and two starting with one.
* Set $(k,3)$ to $eL$.

In category $q$ put the negatives of these entries. In category $t$ put a single one at $(0,0)$. Everything else is zero. Thus

$$
\langle 1,w\rangle=1,\qquad
D=\|w\|^2=4\sum_{j=0}^k4^j+2eL^2+1,\qquad
4L^2\le D\le9L^2.
$$

We can span $w^\perp$ inside the block by exactly $4M-1$ legal columns. Describe a column by the equation it imposes on a vector orthogonal to it.

1. Force each zero position to zero with its singleton.
2. In each of $p,q$ equate the two designated entries at every level. When the optional entry is on, equate it to the final level. Each equality uses a signed line.
3. For $j<k$ equate the sum at the two designated addresses of level $j$ to the sum at $(j+1,0),(j+1,d_j)$. The four addresses form an affine plane because each pair has XOR $d_j$. The signs are positive on one level and negative on the next, an affine sign. Since $d_j\ne d_{j+1}$, the second entry at the next level is forced zero. This doubles the value.
4. Force the two starting values of $p,q$ to sum to zero and the entry in $t$ to equal the start of $p$. These are two more signed lines.

All columns are supported inside one or two categories. The equations leave the initial value in $p$ free and determine everything else. The number of equations is one less than the number of points, proving independence. Combine the lists on disjoint blocks. Their total size is $s=B(4M-1)$.

### Exact refitting formula

The residual on block $b$ is $w_b/D_b$, so $16/9\le U=\sum_b1/D_b\le4$. Given any candidate $\phi$ write $d_b'=\langle w_b,\phi_b\rangle$. The fraction recovered after adding it and **fully refitting** is

$$
\frac{(\sum_b d_b'/D_b)^2}{U\sum_b(d_b')^2/D_b}.
$$

A zero denominator gives no improvement. It remains to bound this ratio simultaneously for the entire dictionary.

### One random list works against all candidates

Fix a candidate before the block choices. Let $A$ count blocks where it has any nonzero entry in categories $0,1,2$. The other blocks give zero. On each active block $|d_b'|\le 11L$ by summing absolute entries of $w_b$. Interchanging $p,q$ cancels the two large arrays in expectation and leaves $D_b$ unchanged. Therefore

$$
|\mathbb E(d_b'/D_b)|\le1/(4L^2),\qquad |d_b'/D_b|\le3/L.
$$

The denominator has a separate guarantee. Choose a nonzero entry in one active category and a missing category among $0,1,2$, which exists because $\phi$ lies in a pair. With probability $1/(6M)$ these are respectively $p,q$ and the optional position shifts onto the chosen entry. Toggling $e$ then changes $d_b'$ by exactly $\pm L$. At least one of the two choices gives $|d_b'|\ge L/2$. Thus this event has probability at least $1/(12M)$.

For completeness the concentration estimates used here follow from elementary exponential moments. For a centered variable in an interval of length $6/L$, the second derivative of the log moment generating function is a tilted variance, at most $9/L^2$ by measuring deviations from the midpoint. Integrating twice, multiplying over independent blocks and optimizing the exponential Markov bound shows that the two-sided deviation above $C n\sqrt A/L$ has probability at most $2\exp(-C^2 n^2/18)$ for $A>0$. Thus except for that probability,

$$
\left|\sum_b d_b'/D_b\right|\le A/(4L^2)+C n\sqrt A/L.
$$

For the count $X$ of blocks with $|d_b'|\ge L/2$, set $\mu=A/(12M)$. Independence gives $\mathbb E[2^{-X}]\le\exp(-\mu/2)$. Hence $\Pr(X<\mu/2)\le \exp(-(1-\ln 2)\mu/2)$. When $A\ge C' M n^2$ and $X\ge\mu/2$ the denominator sum $\sum_b(d_b')^2/D_b$ is at least $A/(864M)$.

There are at most $6\cdot2^{n(n+1)+1+n+\binom n2}$ candidate descriptions, since at most $n$ independent affine equations describe any nonempty support. Choose absolute constants $C,C'$ sufficiently large. A union bound gives positive probability that the numerator estimate and the large-$A$ denominator estimate hold for every candidate at once.

For $A\ge C'M n^2$, use $A\le16L^2$ and $U\ge1$ to bound the gain by $O(M n^2/L^2)$. For smaller $A$, Cauchy–Schwarz bounds the gain by $\sum_{b\ {\rm active}} 1/(UD_b)\le A/(4L^2)$, giving the same order. Finally $s=\Theta(ML^2)$ and $M=O(n)$ yield $O(n^4/s)$. This proves existence. The proof does not claim a deterministic construction of a simultaneous good seed.

## 4. What remains for the universal argument

Every trajectory obeys Section 2. An arbitrary independent list with an optimal rational fit need not obey that history. On the example the relative gain from a single new column can be exponentially small even though adding two complementary columns solves the whole input. An argument using just coverage and optimal refitting would apply to these lists and cannot yield the proposed rate. A proof for greedy selection must use additional properties of its path, especially once the selected checks span many independent directions. Whether that rate holds on actual paths remains open. It is a sufficient condition for short certificates. Finding a maximizer efficiently is a further question.

## 5. Checks

Run `python -B -m sudoku.greedy_reach_checks` from `research/bqp-cancellation-geometry`. The tests check affine supports and exact orthogonal complements, compare the gain formula to rational refits, exercise the randomization argument, and exhaust the first two greedy choices on a three-bit version. They do not certify the asymptotic union bound.
