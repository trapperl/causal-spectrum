# Global elimination for exact-one equations

[Cost of the earlier traversal](total_work.md) · [Compressed rows](global_rows.md) · [Finite checks](global_elimination_checks.py)

**Decision.** There is a global Gaussian elimination procedure that is exact on every input. Its full matrix has exponential dimension. There is a polynomial bound at any fixed degree, with an inconclusive outcome allowed. The proof below isolates the gap on both sides of the decision and explains why combining every row at once does not remove it. The lower bound for compressed refutations in the companion note is a research draft. No claim about all polynomial-time algorithms follows.

## 1. The exact operator

For positive Boolean exact-one triples use the two failure polynomials over the binary field

$$
g_1=1+x+y+z,\qquad g_2=xy.
$$

Both vanish exactly when one position is true. Repeated positions are allowed. We can first eliminate all parity equations by Gaussian elimination. Inconsistency rejects. Otherwise substitute an affine parameterization of the solutions. The remaining failures are products of two affine forms, as in [the previous derivation](total_work.md). We can also retain the original variables and both failures.

Let $n$ count bits in the chosen coordinates, $g_1,\ldots,g_s$ be all remaining failures, and $S$ their common zero set. Use the ring

$$
R=\mathbb F_2[u_1,\ldots,u_n]/(u_i^2-u_i:\ 1\le i\le n).
$$

Its elements are exactly functions on the Boolean cube. The $2^n$ squarefree monomials span by reduction. The $2^n$ point indicators $\delta_a=\prod_{a_i=1}u_i\prod_{a_i=0}(1+u_i)$ separate the points and hence form another basis. This proves uniqueness of the reduced polynomial.

Two linear maps use the same multiplication operations.

$$
A:R^s\to R,\quad A(q)=\sum_j q_j g_j,\qquad
H:R\to R^s,\quad H(f)=(g_1 f,\ldots,g_s f).
$$

**Theorem.** The image of $A$ is exactly the functions vanishing on $S$, and the kernel of $H$ is exactly the functions supported on $S$. In particular,

$$
R=\operatorname{im} A\oplus\ker H,\qquad
\operatorname{rank}A=2^n-|S|,\qquad
\dim\ker H=|S|.
$$

**Proof.** At a bad point $a$ some failure equals one, so $\delta_a=g_j\delta_a$ lies in the image. Every image vanishes on every good point. At a good point any function value is allowed by $H(f)=0$, and every bad point must have value zero. The two sets of point indicators partition a basis. This is a direct sum of function spaces. The two displayed matrices need not be transposes in the monomial basis.

This gives two exact conclusions. If $1\in\operatorname{im} A$, reject. If $\ker H$ contains a nonzero function, accept. In the latter case one can fix bits in turn, keeping a nonzero restriction of that function, and lift through the initial elimination. A nonzero reduced polynomial has at least one nonzero child since its two restrictions determine it.

## 2. Total cost and where it grows

The rank argument does not require enumerating an example. In the original coordinates a single positive triple already rules out at least half the cube by odd parity. In reduced coordinates any nonzero product of two affine forms equals one on at least one quarter of the cube, since that event fixes at most two independent parities. Thus for any nontrivial residual system,

$$
\operatorname{rank} A\ge 2^{n-2}.
$$

A basis explicitly spanning the entire image is exponentially large in $n$ in **any** linear coordinates. In addition, every nonzero image ideal contains a point indicator and that function has degree $n$. A global proof that requires completing this entire space is therefore too expensive. These observations alone say nothing about a targeted test of membership of the one vector $1$.

**Early tests.** Write $V_d$ for the span of squarefree monomials through degree $d$, and $D_d=\sum_{i=0}^{\min(n,d)}\binom ni$. Use the following tests at each stage $d=0,\ldots,n$.

1. To accept, look for a nonzero kernel vector of $H$ with input in $V_d$. Form every coefficient equation through degree $\min(n,d+2)$. **Do not discard the top two degrees.**
2. To reject, test whether $1$ is in the span of all $u^Tg_j$ with $|T|\le d$. Here $u^T$ denotes the product indexed by a subset. Again keep the full output through degree $\min(n,d+2)$. The coefficients of the linear combination give all the multipliers at once.
3. Stop at the first success. If neither succeeds, the stage is inconclusive. At $d=n$ the theorem guarantees that one succeeds.

**Decreasing quantity and work.** Within a linear system, every pivot decreases the number of unpivoted columns. Bound the cost of *constructing* the system and scanning even dependent rows as well. Put $D=D_{\min(n,d+2)}$ and let $N$ be one plus the original bit length. The two matrices have dimensions at most $sD$ by $D$ and $D$ by $sD$, respectively, up to one extra right-hand side. Every entry can be generated in polynomial work in $N$ from the monomial indices, using $u^Iu^J=u^{I\cup J}$. Failure polynomials have at most $O(N^2)$ terms. Row reduction over bits, including the cost of indices of length $O(N)$, therefore takes at most $\operatorname{poly}(N)D^3$ work and $\operatorname{poly}(N)D^2$ space. There are at most $n+1$ stages and at most $n$ witness restrictions. With a dense implementation a loose indexed bit bound through stage $d$ is $O(N^8 D^3)$, including constructing both matrices, scanning for pivots and the initial elimination. This bound does not use $d$ as advice.

Each fixed degree is polynomial. The last stage has $D=2^n$. For $d\ge n-2$ the dense output basis already has that many entries. Sparse storage and early termination require separate arguments below.

## 3. Can a small accepting vector always be found after linear elimination?

Use the same quantities as [the parity traversal](total_work.md#3-what-a-sparse-parity-sum-could-buy). Select a maximal sequence of $p$ products whose pairs of linear parts are jointly independent. Use the two factors of each as coordinates, and complete them to an affine basis. Fixing the $2p$ factors makes all remaining products affine. For a nonempty $S$, let $t$ be the smallest residual rank among the consistent slices. Let $d_+$ be the minimum degree of a nonzero binary function supported on $S$.

$$
\boxed{p+t\le d_+\le 2p+t.}
$$

**Proof.** Flipping both coordinates of each selected pair makes its forbidden value $(0,0)$. Write $y$ for the paired coordinates and $z$ for the rest. Affine bijections preserve degree since substitution and its inverse cannot increase it. Every monomial in a reduced accepting function must contain at least one coordinate from **each** pair. Otherwise setting that pair to zero leaves a nonzero reduced polynomial, contradicting the support condition.

Choose $y_0$ with a nonzero restriction. Its support in $z$ lies in an affine subspace of codimension at least $t$. On making that subspace a coordinate face by an affine change on $z$ alone, flip the fixed bits to one. A function supported there must contain every fixed bit in every monomial. Hence its degree in $z$ is at least $t$. Restricting $y$ cannot create a new $z$ monomial, so at least one original term uses at least $t$ residual bits in addition to its $p$ paired bits. Conversely the indicator of a largest consistent slice uses just $2p+t$ affine equations. This proves both bounds.

In particular, if an accepting vector of degree $d$ exists, the earlier traversal already works in $O(N^4 3^d)$ time without finding that vector. The new operator does not make a large packing disappear. Unbounded $p$ is possible even after parity elimination, for example on independent positive triples with one free pair per triple. That example concerns the degree criterion only. Easy satisfiable inputs can have high $d_+$.

## 4. Can a small contradiction always be found?

This is the more important question for the [one-sided proof strategy](strategy_verdict.md#3-a-stopping-rule-for-the-universal-proof). It would suffice to find a contradiction quickly just on impossible inputs. A failed search for a small accepting vector cannot rule out that strategy.

On the [previous impossibility construction](factored_lower_bound.md), the map $P$ in the audit kills every initial failure and every product of such a failure by a polynomial of degree at most $B-2$ with $B=\lfloor m^2/36\rfloor$, but $P(1)\ne0$. The affine substitution of the positive-triple variables does not increase degree. Consequently **unlimited simultaneous row combinations at these degrees cannot produce a contradiction**. This applies also after eliminating the parity equations: the substituted tuple satisfies those equations identically, so its free coordinates are affine forms and reconstruct the same tuple. The [companion argument](global_rows.md) treats even high-degree factored coefficients.

Under that draft, reaching the needed degree in the dense stage algorithm costs superpolynomial work. The affine residual dimension must be at least $B-1$, since otherwise the full space would already give a contradiction. Thus even the columns representing monomials on $B-2$ chosen residual coordinates give at least $2^{B-2}$ entries by that stage. The original inputs have length $O(m^3\log m)$.

## 5. Decision

This global operation preserves existence and has a complete finite work bound. The rank and degree arguments expose distinct costs. Explicitly spanning the full image is too expensive. The accepting test can require high degree. On the negative side a short refutation in the specified factored binary representation is blocked by the [research draft](global_rows.md). There is no demonstrated polynomial worst-case bound.

The next standard for a proposed improvement is a way to test the single membership question $1\in\operatorname{im} A$ without constructing the image or writing out the kind of certificate bounded here. This describes the remaining difficulty. It supplies no new algorithm for it. This note adds no puzzle-specific exceptions or solver changes.

[Finite algebra checks](global_elimination_checks.py) · [References and compressed proof model](global_rows.md)

## Checks and status

Run from the parent research directory with assertions enabled.

~~~sh
python -B -m sudoku.global_elimination_checks
python -B -m sudoku.factored_audit_checks
~~~

On all 1,024 systems of distinct positive triples with repetition allowed within a triple on three declared bits, the two rank identities agreed with brute force. The tests found 23 satisfiable and 1,001 impossible systems. They also checked the minimum accepting degree on the 609 nonempty residuals in 720 seeded systems, and 800 weighted row identities with eight to eleven parents. The latter test checks the pointwise cancellation identity only. It does not establish the low-degree dimension estimate, the torus separation lemma, or the asymptotic lower bound. Independent review remains necessary.
