# What the compiler can already decide

[Limits of affine compression and rational precision](affine_precision.md) · [Modular proof](affine_precision_proof.md) · [Checks](affine_precision_checks.py)

[Previous rank theorem](target_moments.md) · [Implementation](rank_bridge.py) · [Reproducible checks](rank_bridge_checks.py) · [Limits of global elimination](global_elimination.md)

**Research draft.** The existing quantum compiler solves every explicit instance of the preceding scalar-query construction in polynomial time. The previous query lower bound remains intact. Combining two other tools gives a test that can tolerate errors and recover witnesses. Section 3 shows why even finding a positive certificate for a *known* unique solution poses a universal difficulty. Neither complexity-class equality follows.

## 1. Read the equations before probing them

Use the [unchanged compiler](../predictive_compiler.py) with zero phase. Its `_basis` XORs entire Boolean equations over the binary field, ordering quadratic terms above linear terms above constants. Its `_simplify` eliminates a variable whenever a row has an affine pivot and substitutes the result everywhere. This takes at most $n$ eliminations on $O(n^2)$ monomials and $m$ equations. Each substitution bijects the reduced solutions with the previous solutions. The optional later rule for a variable appearing only linearly is also bijective because the chosen equation uniquely specifies that variable.

**Theorem.** For every $k$, all choices of slots, masks and parity in the [query construction](target_moments.md#construction), every shuffle of the checks, and every invertible affine reparameterization of its free inputs, the routine returns an exact count without needing the optional later rule. The code receives only the polynomials and the free dimension.

**Proof.** At any stage before that rule, the remaining equations span the restrictions of the original equations. XOR row operations preserve the span, and substitution is linear on functions of the old inputs. The pivot equation restricts to zero. Suppose no contradiction and no affine pivot remains. Then the span contains no nonzero affine polynomial, since in an echelon basis the highest pivot of any nonempty combination survives.

In each block the span contains the restrictions of

$$
zw\oplus z(1+w)=z,\qquad a(1+b)\oplus ab=a.
$$

Here $1+w$ denotes binary addition. All the original coordinates are still affine in the remaining bits, so $z$ and $a$ vanish identically. The equations $(1+z)u$ and $c(1+a)$ now give $u=c=0$, after which $b(1+c)$ gives $b=0$. Every original equation vanishes identically. Thus no nonempty unresolved basis can remain. The imposed parity is inconsistent for $\beta=1$. For $\beta=0$ only the $k$ coordinates $w$ are free, giving $2^k$ solutions. The proof uses the block names. The calculation never has to recover them. The same argument survives any invertible XOR mixing of the output rows.

The scalar interface had no coefficient access. Its $(7/4)^k$ deterministic lower bound therefore says nothing about this procedure. The earlier paper already explained why a reader who recognizes the construction can solve it. This argument establishes automatic recovery by the existing code.

## 2. Two fits in place of full moments

Let $g_i$ be binary quadratic failure bits, $V=\sum_i g_i$ in ordinary integers, and $c_0$ the solution count. The earlier matrix $H_1-H_0$ evaluates $\sum_x(V-1)p(V)^2$ on a coefficient vector for $p$. It has a negative direction exactly when $c_0>0$, by choosing a polynomial supported on level zero. Following the [quantum sign test](../gap_sign.md), ask for such a direction directly. The trial functions below may depend on all input coordinates. They need not be polynomials in $V$. No quantum promise gap is assumed.

Choose $d$ features from the following class, with $A_j$ specified by affine equations and $Q_j$ any binary quadratic. The full cube is allowed.

$$
\phi_j(x)=g_{i_j}(x)\,\mathbf 1_{A_j}(x)(-1)^{Q_j(x)},\qquad
R_a=1-\sum_j a_j\phi_j .
$$

**Certificate theorem.** With separate rational fits,

$$
L=\max_a\sum_x (1-V)R_a^2\ \le\ c_0\ \le\
U=\min_a\sum_x R_a^2 .
$$

Every residual equals one on solutions. Elsewhere $1-V\le0$. Hence $L>0$ certifies SAT and $U<1$ certifies UNSAT by integrality. All other outcomes are inconclusive. Enlarging the feature list can only improve the bounds.

**Computing the extrema.** Minimize $\sum wR_a^2$ for $w=1$ and for $w=V-1$, negating the second minimum. Form $G_{ij}=\sum w\phi_i\phi_j$ and $b_i=\sum w\phi_i$. Even for the second weight, the features vanish wherever the weight is negative. Thus $G$ is positive semidefinite. Any null vector gives a feature combination vanishing on the positive-weight points and hence is orthogonal to $b$. Solve $Ga=b$ with [the Sudoku rational fit](xor_moments.py), including singular systems. The minimum is $\sum w-a^\top b$.

On an intersection $A$ of at most two supports, let $W_A(p)=\sum_{x\in A}(-1)^{p(x)}$. Use `_simplify` on the affine constraints with phase $p$, then `quadratic_sum` on free bits. An inconsistent intersection contributes zero. Use $g=(1-(-1)^g)/2$ twice for a Gram entry. For weight $V-1$, replace each $W_A(p)$ by

$$
\frac{(m-2)W_A(p)-\sum_i W_A(p\oplus g_i)}{2}.
$$

Both fits together require $O((m+1)(d+1)^2)$ restricted quadratic sums plus rational elimination. The integer entries have $O(n+\log(m+2))$ bits. The minors have polynomial bit length by the determinant bound, so exact elimination with reduced fractions is polynomial. This prices verification and fitting for the supplied list. Discovery costs are separate.

**Witness.** If the second minimum is negative, retain its coefficients. The cost is additive across either split on a bit. Compute the zero half and keep it if negative, otherwise keep the one half. After $n$ restrictions negative cost forces $V=0$. This takes at most $n$ more form evaluations, with no refitting.

**Strict examples.** With features just $g_i$, three independent disjoint pair products give $L=80/3<27<32=U$. The two-bit failures $(1+x)(1+y),x\oplus y,x$ give $U=1/3$. Both decisions succeed with nonzero fitting error. Eight disjoint pair products give $L=0$ and an inconclusive result.

## 3. A universal test with a known solution

**Reduction.** Suppose a deterministic polynomial-time constructor can supply a polynomial list attaining $L>0$ whenever a product system has the all-zero word as **its unique solution**. It may rely on that promise. Then arbitrary product-system satisfiability is in P. Even the mere existence of such polynomial lists on all promised inputs, without discovery, would give polynomial certificates of unsatisfiability for the full class.

**Proof.** Take any input with failures $a_i(x)b_i(x)$ for affine factors. Introduce a bit $t$. Replace every affine factor $\ell(x)+c$ by $\ell(x)+ct$, add $x_j(1+t)$ for each input bit, then duplicate every check. The branch $t=0$ has just the zero solution. The branch $t=1$ reproduces the original solutions. Every nonsolution has at least two failures. The construction is linear in the explicit description up to index encoding. For general quadratic polynomials one can instead replace the constant term $c$ of each polynomial by $ct$.

If the original system is impossible, the augmented system meets the promise. For any successful fit on it,

$$
0<\sum_x\sum_{t=0}^1 (1-V')R^2
\ \le\ 1-\sum_x R(x,1)^2.
$$

Restrict the fitted features to $t=1$. Guard terms vanish, duplicates can be retained, affine supports restrict to affine supports or empty sets, and phases stay quadratic. This gives a valid upper certificate $U<1$ for the original system. If the original has a solution, *every* such restricted residual equals one there and the certificate must fail. Run the promised constructor with its polynomial clock, validate the description and recompute the restricted upper test. Treat timeout, malformed output or failure to certify as SAT. No behavior outside the promise is required.

It is essential to check the **restricted upper bound**. A positive lower bound on the padded system alone always concerns an already satisfiable system.

The class includes positive exact-one triples via failures $1\oplus x\oplus y\oplus z$ and $xy$, with the first multiplied by one. To reduce 3-SAT directly, introduce an exact-one selector triple for each clause and impose $s_j(1+\ell_j)=0$ for each selector and its Boolean literal. The selectors can choose a true literal precisely when the clause holds. This uses constant overhead per clause. See also the [project encoding](global_elimination.md). Thus the deterministic hypothesis suffices for P = NP, and polynomial certificate existence would imply NP = coNP. The converses for this representation have not been shown. This is a test of the proposed proof strategy, with no assumption that arbitrary SAT algorithms must fit these functions.

## 4. What affine support buys

For odd $n\ge7$ take failures

$$
x_i(1+x_{i+1}),\quad x_i(1+x_{i+2})\quad (i\bmod n),
\qquad x_0x_3,\quad x_1x_4.
$$

Each step size forms a directed cycle. Every nonconstant word has a transition from one to zero on each cycle. All ones fails both final checks. Only zero succeeds, and all other words have at least two failures. Distinct quadratic monomials preclude affine pivots, and every variable is coupled, so the compiler's simplification alone stops.

**Without supports.** Suppose $L>0$ with $d$ features on the full cube. Then $R(0)=1$ and $\sum_{x\ne0}R(x)^2<1$. For affine phases, each feature uses at most four Fourier characters because it depends on a two-bit check multiplied by one character. Thus $R$ has at most $1+4d$ frequencies. Cauchy–Schwarz and Parseval in the uniform normalization give

$$
1=R(0)^2\le(1+4d)2^{-n}\sum_x R(x)^2
< (1+4d)2^{1-n}.
$$

This requires exponentially many features even with perfect selection. The same argument for quadratic phases of polar rank at most $r$ gives $1+4d\,2^r>2^{n-1}$. Indeed translation along the polar kernel changes a phase by a constant, fixing the frequency on that kernel and leaving at most $2^r$ choices.

**With supports.** Partition the nonzero words as follows.

* For $x_0=0$, choose the last one at $i\ge1$. The edge from $i$ to its successor fails.
* For $x_0=1$, choose the first zero among positions $1,2,3$ if present. The preceding edge fails.
* Otherwise the first four bits are one and $x_0x_3$ fails.

Each part is an affine subcube. Its indicator times its named failure is the indicator itself. The $n+3$ terms sum to the indicator of every nonsolution, so $L=U=1$. More generally any supplied disjoint affine partition of the nonsolutions with a named failure on each part suffices. No partition is required by the fitting algorithm. The example proves an exponential separation from the full-cube affine-phase fit on the same equations. Other reasoning, including ordinary implication propagation around the cycle, can solve these inputs cheaply.

### Benchmark for unrestricted quadratic phases on the full cube

For clarity, the preceding Fourier argument does not cover arbitrary ranks. Here is a more precise benchmark. The following two polynomial-size existence statements are equivalent.

1. The cycle systems above admit $L>0$ with full-cube quadratic phases for every odd $n\ge7$.
2. In every dimension $N$ there is a polynomial-length rational sum of quadratic signs $P$ with $P(0)=1$ and $\sum_{y\ne0}P(y)^2<1$.

We mean polynomial bounds uniform in the dimension on list length and coefficient bit lengths. The second condition asks for concentration at one point. It differs from the **exact** quadratic uncertainty question discussed in [Peleg, Shpilka and Volk, equation (1.4)](https://eccc.weizmann.ac.il/report/2021/077/download/). No conjecture about exact representations is used here.

**Forward.** The fitted residual expands into at most $1+2d$ quadratic signs by expanding only $g_i$. It already has the stated concentration. Restrict a slightly larger odd dimension to the target by setting extra bits to zero. The rational fit gives polynomial coefficient lengths.

**Reverse.** Use $N=4n$. For each subcube in the above partition write its indicator as $[D(x)=0]$ for an affine difference vector $D$ of its prescribed bits. Replace the indicator by $P(BD(x))$ for a binary matrix $B$ of the appropriate dimensions. This is still a sum of quadratic signs by affine substitution. It is exactly one on the part. For a uniformly random matrix and any point outside the part, $BD(x)$ is uniform on $N$ bits. The expected squared error summed over all $x$ is below $2^{n+1-N}$. Choose a matrix with at most that error separately for each part. Multiplication by the named failure cannot increase the error. The triangle inequality bounds the resulting squared error against the solution indicator by $(n+3)^2 2^{n+1-N}$. Multiplying by $2n+1$, the maximum possible positive penalty, still gives less than one for $n\ge7$. Thus $L>0$.

This reverse construction also works deterministically given $P$. For a part prescribing $t$ bits, define the columns of $B$ successively. With $j$ fixed columns the newly covered vectors have a one in position $j+1$, earlier bits arbitrary and later bits zero. A uniform next column makes their total expected squared value below $2^{j+1-N}$. Fix that column bit by bit, choosing the lower conditional mean. Each mean sums $P^2$ over earlier bits and the remaining random column bits, hence uses polynomially many quadratic sums by expanding pairs. Summing over $j$ and multiplying by $2^{n-t}$ for free input bits gives the required bound. This only prices the conversion given the point approximation.

The supported fit bypasses this benchmark directly. Section 3 still applies to that stronger fit. Any proposed universal construction should face that reduction before further benchmarks are added.

## Checks and limits

Run `python -B -m sudoku.rank_bridge_checks` and `python -B -m sudoku.target_moment_checks` from `research/bqp-cancellation-geometry`. Add `--large` to the first for the larger scrambled compiler checks. These are research tests, separate from the frozen solver.

* The compiler checks use all 21 one-block secrets and both parities, then one secret at each larger size with both parities, shuffled checks and invertible affine input changes. The extended run reaches 32 blocks, 191 free bits and 224 failures.
* On 120 small quadratic systems, direct enumeration checks both matrices and vectors including supported terms, count bounds, witnesses and every conclusive compiler result. Independent examples check strict inequalities and abstention.
* Cycle tests check the cover pointwise and fit both bounds at sizes 7, 9 and 11. Both selector constructions are checked on all 16 two-bit failure sets. The selector tests deliberately use exhaustive covers to check the implication. They give no bound on finding a small cover.
* The proofs supply the asymptotic claims. No general fast list constructor or impossibility theorem for all representations has been established.
