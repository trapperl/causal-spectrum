# Testing only the constant vector

[Compiler recovery, sign certificates and the known-solution reduction](rank_bridge.md) · [Checks](rank_bridge_checks.py)

[Global elimination](global_elimination.md) · [Earlier failure moments](xor_proofs.md) · [Quantum parity averages](../joint_pattern_proof.md) · [Checks](target_moment_checks.py)

**Verdict.** The decision can be expressed as the difference between two ranks of matrices of order at most $m+1$, where $m$ counts failure bits. The conversion never asks for a basis of the full ideal. Materializing the two matrices exactly is as hard as general witness counting under polynomial-time reductions. A separate, unconditional lower bound applies when the equations are accessible only through two specific types of scalar query. It does not apply to arbitrary processing of the explicit equations. There is no universal polynomial-time decision bound here.

## 1. A small matrix for the one question

Let $g_1,\ldots,g_m$ be Boolean failure bits on $n$ free bits. Each check is an affine bit or a product of two affine bits over the binary field. This includes the exact-one representation and its residual products after eliminating parity equations. The previous target $1\in\operatorname{im} A$ holds precisely when no word makes every bit zero.

Compute the following sum in the **ordinary integers**, since adding failures modulo two would let two failures cancel.

$$
V(x)=\sum_{i=1}^m g_i(x),\quad
c_j=|\{x:V(x)=j\}|,\quad M_a=\sum_x V(x)^a.
$$

Take $M_0=2^n$, including words with zero violations. Multiplication by $V$ on rational-valued functions, iterated from the constant one, generates $1,V,V^2,\ldots$. This is a [Krylov subspace](https://www.cs.cornell.edu/courses/cs6210/2025fa/lec/2025-11-12.html). Its dimension is the number of occupied levels, at most $m+1$. Indeed $\prod_{j=0}^m(V-j)=0$ pointwise, and interpolation on distinct occupied levels proves independence up to their number.

**Decision theorem.** Form $H_0=(M_{i+j})$ and $H_1=(M_{i+j+1})$ for $0\le i,j\le m$. Over the rationals,

$$
\boxed{\operatorname{rank} H_0-\operatorname{rank} H_1=\mathbf 1[c_0>0].}
$$

Thus equal ranks prove impossibility and a difference of one proves existence.

**Proof.** Let $W_{ij}=j^i$ for $0\le i,j\le m$, with $0^0=1$. Distinct evaluation points make $W$ invertible. Then

$$
H_0=W\operatorname{diag}(c_j)W^\top,\qquad
H_1=W\operatorname{diag}(j c_j)W^\top .
$$

Only the zero level can disappear. This proves the result even when some other levels are missing, including an empty check list. No floating-point rank tolerance is involved.

**Cost after obtaining the entries.** The matrices require $2m+2$ integer moments. Each has $O(n+1+m\log(m+1))$ bits. Fraction-free elimination has polynomial bit cost since minors have polynomial bit length by the determinant bound. The small dimension concerns the span. Writing the generating vectors in the basis of individual words would still require exponentially many entries.

## 2. Why obtaining the entries is a stronger demand

Exact moments $M_0,\ldots,M_m$ recover **every** $c_j$ by solving the Vandermonde system $M=Wc$. In particular one may sum the coefficients of the polynomial $\prod_{j=1}^m(1-z/j)$ against these moments to obtain $c_0$. This explains why computing the entire matrix would also solve an exact counting problem.

There is a sharper test. Even promise that **the input has exactly one solution and supply it in advance**. Computing these moments is still #P-hard for the listed failure-function representation with repeated checks allowed.

**Proof.** For any circuit $F$ on $r$ input bits, accept $(t,w)$ exactly when

$$
(t=0\ \land\ w=0^r)\quad\lor\quad (t=1\ \land\ F(w)=1).
$$

Use the [one-extension gate-to-triple encoding](../joint_counting_proof.md#1-a-verifier-can-be-represented-without-changing-its-count). Keep all wires including $t$ and both failure bits per triple. Put every failure twice in the list and append the single bit $t$. An affine bit can also be written as its own square. A violated base check now costs at least two. Therefore

$$
c_0=1,\qquad c_1=|\{w:F(w)=1\}|.
$$

The unique zero-cost assignment is constructed just by evaluating the known accepting input. Yet the exact moments give the arbitrary count at level one. The same proof works after solving the base parity equations **if the final penalty bit remains a penalty**. Here the list and its multiplicities are part of the moment task. A decision algorithm is free to simplify them or ignore positive levels.

Conversely $M_a$ for $1\le a\le 2m+1$ counts a word together with an ordered list of $a$ failed indices, with repetitions allowed. These witnesses are polynomially verifiable. The reduction therefore characterizes the cost of producing all entries under polynomial-time oracle reductions. For the standard counting background see [Trevisan's notes on #P](https://users.cs.duke.edu/~jr12/courses/complectures/Trevisan/lecture09.pdf). This is not an unconditional exponential-time lower bound, or a counting hardness result for the rank difference alone.

## 3. Can cheap queries bypass most entries?

Two tools already in the project compute exact scalars in polynomial time on the residual products. Let the word be uniform and let a query select any subset $I$ of the check indices.

* A **joint failure query** gives $\Pr[\forall i\in I,\ g_i=1]$. Fix both affine factors of each selected check to one and use binary elimination. The [earlier failure calculation](xor_proofs.md#2-a-common-space-for-testing-all-restrictions) uses related local moments.
* A **parity query** gives $\mathbb E(-1)^{\sum_{i\in I}g_i}$. The exponent modulo two is quadratic. The [quantum calculation](../joint_pattern_proof.md) uses these means. To see tractability, select any cross term $uv$ and write the phase as $uv+uA+vB+C$ with $A,B$ affine in the other variables. Summing out the two bits replaces their part by $2(-1)^{AB}$ and leaves a quadratic phase. Continue until only an affine sign remains.

Each fixed-order $M_a$ needs at most $m^a$ joint queries by expanding the power and using $g_i^2=g_i$. This gives no polynomial bound for growing $a$.

**Query theorem.** In a model given only $n,m$, the grouping described below, and access to these two scalar queries, any deterministic algorithm correct on every product system requires at least $(7/4)^k$ queries in the worst case for $n=6k-1$ and $m=7k$, for every $k\ge1$. Each check uses two independent affine factors. The algorithm can mix the queries adaptively and use unlimited processing between calls. It may also receive all $M_a$ for $0\le a<2k$ for free. The model does not give it the coefficients, per-input restrictions, arbitrary weighted averages, or a joint success query.

### Construction

Use $k$ independent blocks, each initially six uniform bits $(u,z,w,a,b,c)$ with $X=(a,b,c)$. In each block choose a secret slot $h$ among three and a secret nonzero three-bit mask $s$ among seven. Report three failure bits, inserting $(1+z)u$ at slot $h$ among $zw,z(1+w)$ in their listed order. Report another four failure bits

$$
a(1+b),\quad b(1+c),\quad c(1+a),\quad ab .
$$

All expressions inside a bit are evaluated modulo two. Across the blocks condition the uniform input on one affine equation

$$
\bigoplus_{i=1}^k (u_i+s_i\cdot X_i)=\beta.
$$

Solving for $u_1$ leaves exactly $6k-1$ independent free bits. Substituting into the outputs leaves products of affine factors. In particular the substituted $u_1$ is nonconstant and independent of $z_1$, including at $k=1$. The inputs are succinct.

The last four failures vanish exactly for $X=000$ because the first three imply $a\le b\le c\le a$, and $ab$ excludes all ones. Vanishing of the first three forces $z=u=0$, leaving $w$ arbitrary. Consequently $\beta=0$ gives $2^k$ solutions and $\beta=1$ gives none.

### Why exponentially many scalar probes can be needed

Before conditioning, the first three outputs are uniform on $000,100,010,001$ and independent of the last four. Hence the unconditioned answers are common to all secrets. Use those as the baseline transcript. For either kind of query the tested function $Q$ factors across blocks and within each block into a first and second part. The conditional answer is exactly

$$
\mathbb E Q+(-1)^\beta
\prod_i\left(\mathbb E[Q_{i,1}(-1)^{u_i}]\right)
       \left(\mathbb E[Q_{i,2}(-1)^{s_i\cdot X_i}]\right).
$$

This follows by expanding twice the indicator of the conditioning equation. It is balanced since $u_1$ is free before conditioning.

1. For a joint failure query the first factor in parentheses vanishes unless the only selected slot in the first group is $h$. Choosing none leaves an unbiased sign, choosing two is impossible, and either other singleton is independent of $u$. At most $1/3$ of the slots survive per block.
2. For a parity query the second part is a quadratic sign on three bits. Such a sign has at most four nonzero parity coefficients. For an affine phase there is just one. Otherwise its alternating polar matrix has rank two and a nonzero kernel direction $d$. Translation by $d$ changes the phase by a constant. Pairing words along that direction forces a single affine equation on all masks with nonzero coefficient. At most four of the seven nonzero masks can survive per block.

Thus each query disagrees with the baseline for at most a $(4/7)^k$ fraction of the $21^k$ secrets, even allowing both types. After fewer than $(7/4)^k$ queries on the baseline path, a union bound leaves a secret for which every answer is identical for the two values of $\beta$. The deterministic algorithm must give the same verdict and be wrong on one. Adaptivity makes no difference because the path was fixed by the common answers. The baseline need not itself be a legal instance because each short transcript has legal realizations.

The same construction gives a bounded-error randomized lower bound. Take a uniform secret and an independent fair $\beta$. For fixed coins and at most $q$ queries, the probability of ever leaving the baseline path is at most $q(4/7)^k$ by the same union bound. Off that exceptional set $\beta$ remains uniform, so success is at most $1/2+q(4/7)^k/2$, also after averaging over coins. Worst-case success at least $2/3$ requires $q\ge (7/4)^k/3$.

For a nonzero correction a joint query must touch both groups of all $k$ blocks. A term of $V^a$ with $a<2k$ cannot do this. Hence all those moments agree for every secret and both verdicts, proving the free-data assertion.

**Scope and stopping rule.** With the actual factors in hand one can read the construction and use its global parity immediately. These systems are not evidence of hardness for solvers that read the equations. Their function is to prove an information limit for two scalar interfaces. We have reduced the dimension of the membership test, separated its decision bit from the full counting data, and ruled out a guaranteed polynomial shortcut using only those probes. Neither exact moment construction nor further sampling of this kind supplies a universal proof. No claim is made that P differs from NP.

## Checks

Run `python -B -m sudoku.target_moment_checks` from the parent research directory. The [checks](target_moment_checks.py) verify the constant-vector test on all 1,024 positive triple systems on three bits with repeated positions allowed, yielding 196 distinct moment records. They also test all 16 two-bit predicates for the unique-solution encoding, all 21 one-block secrets for every mask of both query types, and three two-block distributions. These finite tests support the identities. The asymptotic argument is a research draft and needs independent review.
