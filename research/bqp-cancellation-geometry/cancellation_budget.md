# A cancellation budget from the gates

[Previous decision compiler](reuse_compiler.md) · [Implementation](cancellation_budget.py) · [Checks](cancellation_budget_checks.py) · [Run log](cancellation_budget_checks.log)

Next · [Paying for every representation change](rewrite_budget.md)

**What this proves.** For any supported gate list, the compiler computes an integer $d$ during exact preprocessing, unless it already proves zero output sign. With $D=1+\max(0,d)$, a deterministic pass decides the winner or correctly reports GAP in

$$
\mathrm{poly}(N)\,2^{O(D^2)}
$$

bit operations for input length $N$, with sufficiently scaled limits. The conclusion is polynomial when $D=O(\sqrt{\log N})$. No assumption about a hidden group structure, variable ordering or a supplied parity list is needed for this bound. The exponent can grow on promised inputs. This does not prove P = BQP.

The key is that **the promise itself limits how many times a rank reduction can be needed**. The gate representation sets the initial allowance. Every reduction consumes a definite fraction. At each stage a successful search reduces the remaining tensor, while exhausting the specified search proves that the input lies in the gap. The cost of evaluating all resulting slices is included.

## 1. From gates to a threshold

Use the [joint declaration](joint_compiler.md) for the all-zero input and the H, X, CX and CCX gate set. For $h$ path Hadamards, $k$ surviving checks and $m$ live variables including check multipliers, it gives

$$
s=1-2p=2^{-(h+k)}\sum_x(-1)^{P(x)}
=2^d b(P),\qquad d=m-h-k,\qquad b(P)=\mathbb E_x(-1)^{P(x)}.
$$

$P$ is a Boolean polynomial of degree at most three. The expectation is uniform over the binary cube. Exact pairing first removes affine derivative directions as in the [block pass](block_compiler.md). Removing unused variables leaves the uniform average unchanged. A step replacing a sum by twice a sum over $m'$ variables updates $d$ to $d+1+m'-m$. A complete cancellation or an inconsistent declaration gives $p=1/2$. Use the final $d$ from now on.

The promise gives a **lower** bound on squared bias

$$
b(P)^2\ge \tau,\qquad \tau=\frac{1}{9\cdot4^d}.
$$

This is where the normalization matters. A constant output gap can correspond to an exponentially small bias. A strict upper bound below $\tau$ certifies GAP. Equality is allowed on a promised input.

## 2. An upper bound that composes under restriction

Write $D_vP(x)=P(x+v)+P(x)$ over the binary field. Let $T$ be the alternating trilinear third difference of $P$, and let $B_v(y,z)=T(v,y,z)$. Its matrix is computed from the cubic coefficients. For any subspace $H$ of directions,

$$
b(P)^2\le \mathbb E_{v\in H}2^{-\operatorname{rank}(B_v)/2}.
$$

Indeed, let $f=(-1)^P$. The average of $f$ after a uniform shift in $H$ has the same mean as $f$. Its mean square is $\mathbb E_{v\in H,x}f(x)f(x+v)$, by expanding the square. This bounds the square of its mean. Each correlation is a quadratic bias, since the exponent is $D_vP$. The squared magnitude of a quadratic bias with polar matrix $B$ is at most $2^{-\operatorname{rank} B}$. Squaring and averaging over all differences leaves zero for every difference outside the kernel, since a nonconstant affine sign sums to zero. This proves the bound.

Let $A(T)$ be the minimum of the right side over $H$. It is between zero and one. **The algorithm never computes this minimum.** It is a device for proving the following local inequality. Choose a direction $v$ such that $B_v$ has rank $2r>0$, put $W=\ker B_v$ and restrict the three slots of $T$ to $W$. Then

$$
\boxed{A(T)\le\frac{1+2^{-r}}2\,A(T|_W)\le\frac34 A(T|_W).}
$$

**Matrix step.** For any alternating matrix $M$ on the current space put $B=B_v$, $t=\operatorname{rank}(M|_{W\times W})$, $a=\operatorname{rank}M-t$ and $b=\operatorname{rank}(M+B)-t$. Both excess ranks are nonnegative. Choose a $t$-dimensional subspace of $W$ on which $M$ is nonsingular, by taking a complement to the radical of its restriction. Split off this subspace and its $M$-orthogonal complement. Since $B$ kills the subspace, exactly the same nonsingular block splits off $M+B$. The two remaining blocks differ by a matrix of rank $2r$. Rank subadditivity gives $a+b\ge 2r$. Thus

$$
2^{-a/2}+2^{-b/2}\le 1+2^{-(a+b)/2}\le1+2^{-r}.
$$

The first inequality follows by multiplying the two nonnegative factors $1-2^{-a/2}$ and $1-2^{-b/2}$.

**Combining the steps.** Use a minimizing subspace $H'$ for $T|_W$ and let $M=B_u$ for uniform $u\in H'$. Add $v$ with probability one half. This is uniform on $H'+\langle v\rangle$, even when $v\in H'$. The restricted rank $t$ is exactly the rank for $u$ in $T|_W$. Averaging the matrix step proves the boxed bound. No independence among the original circuit terms is assumed.

## 3. Turning the inequality into an algorithm

Keep the invariant

$$
b(P_{\rm original})^2\le E\,A(T_{\rm current}),\qquad E_0=1.
$$

Here the original polynomial is the one after preprocessing. For a reduction of rank $2r$, record the $2r$ independent row parities of $B_v$, restrict the current tensor to their common kernel and multiply $E$ by $(1+2^{-r})/2$. Keep only the cubic tensor for this planning step. The full lower-degree terms are retained for the final evaluation.

Equivalently, the initial allowance is $R_0=1/\tau=9\cdot4^d$. At each step $R=E/\tau$ must remain at least one on a promised input. In logarithms there is an exact accounting identity

$$
\log_2 R_j+\sum_{i=1}^j\log_2\frac{2}{1+2^{-r_i}}=\log_2 R_0.
$$

Each positive-rank step spends at least $\log_2(4/3)$ bits of this allowance. This identity concerns the compiler's upper bound, not a physical quantity or a count of machine instructions.

**How to find the next step.** If $E<\tau$, stop with GAP. If the cubic terms have disappeared, finish. An optional [single-parity test](joint_compiler.md) can also finish immediately. Otherwise take the least integer $l\ge1$ with $2^{1-l}E\le\tau$.

1. Scan the active coordinate directions for a nonzero matrix of rank below $2l$. If one is found, apply the reduction. Alternating matrices have even rank.
2. Otherwise any active coordinate has rank at least $2l$. The map $v\mapsto B_v$ has rank at least $2l$ as well. Its kernel lies in the kernel of every contraction by symmetry of $T$. Choose $l$ coordinates with linearly independent contraction matrices by elimination.
3. Test every nonzero combination in their span, reusing the coordinate tests. If a matrix has rank below $2l$, it has positive rank by independence. Apply the reduction.
4. If all fail, use this span as $H$ for the current tensor. With $q=2^l$, the right side in section 2 is at most $(2q-1)/q^2<2^{1-l}$. Multiplying by $E$ proves a strict upper bound below $\tau$. Thus this exhaustive failure proves GAP. A resource stop partway through the scan proves nothing.

**Why all slices are covered.** The restrictions used for planning are homogeneous, with pivot variables replaced by parities of the remaining variables. The accumulated forms represent linear functions in the original variables. On every affine translate of their common kernel the cubic part is identical in the free coordinates. Once this part vanishes, all assignments of those parities leave quadratic sums. The code verifies the final list, tries dropping redundant forms, and evaluates the surviving slices on the original polynomial. These are exact sums even if none of the individual slices is promised.

## 4. Total work including rejected directions

For $R_0<1$ the gap is immediate. Otherwise set $L=\lceil\log_2 R_0\rceil$ and $J=\lfloor\log_{4/3}R_0\rfloor$. On a promised input there can be at most $J$ positive-rank reductions. An arbitrary input can spend at most one more before the bound drops below threshold. Each stage has $l\le 1+L$ and adds at most $2L$ parities. A successful plan uses at most $2LJ+1$ parities including the optional last shortcut. This same bound applies to a plan reaching evaluation even on an unpromised input, since it must have kept $R\ge1$.

There are at most $J+1$ scans with at most $m+2^{1+L}$ rank tests per scan. Substitution, pivot selection, dropping forms and all rank tests take polynomial work per operation. The declaration and affine preprocessing take polynomial time in the explicit gate list. The allowance is stored as a rational with polynomial bit length. The code uses integer comparisons rather than rounded logarithms. Final evaluation costs at most $2^{2LJ+1}$ polynomial-time quadratic sums. This proves the stated time bound. The depth-first evaluator needs only polynomial space with sufficient stack depth.

The bound includes a constructive answer to the question of what happens when the current rule gets stuck. There is either a reduction, a small-bias proof or a finished list. The weakness is the potentially large **initial** allowance.

## 5. Why this does not settle arbitrary circuits

Take the [guarded chain](block_compiler.md) of length $n$. Its uniform data and guard contribute $2n+1$ path Hadamards after mask extraction. The joint phase on $5n+1$ variables has $2n$ checks and zero cubic radical. Thus $d=n$. Its sign has magnitude $(1+(2^{n+1}-1)/2^{2n})/2>1/2$. The promise holds for either output complement.

In coordinates from that calculation, fixing the guard, product aliases and guard multipliers to zero leaves $n$ disjoint cubic triples plus quadratic terms. Any single list that eliminates all cubic terms on every slice still works on this subspace. The [fixed-list lower bound](joint_compiler.md) therefore requires at least $n/2$ parities. This particular evaluator enumerates all their values. The exponential risk is real for this method. The [decision pass](reuse_compiler.md) settles the same examples directly by proving that one fair guard value disables every test.

The next structural issue is how to lower the normalization cost **without paying for exponentially many separately compiled branches**. A method that only improves search for a fixed list cannot remove the lower bound above.

## 6. What would P = NP change?

A short, polynomially checkable certificate that always exists on YES inputs and never on NO inputs would let P = NP settle the promise problem. The verifier can act arbitrarily in the gap. P = NP would also find such a certificate bit by bit using prefix queries. The missing premise is a general polynomial bound on certificate size with a sound verifier. Merely guessing parity cuts does not help if evaluating the resulting list still takes exponentially many cases.

There is a more specific conditional connection. When $d=O(\log N)$, a promised input has inverse-polynomial bias. Independent uniform signs $(-1)^{P(x)}$ have variance at most one. Averaging $O(4^{\max(d,0)})$ samples with a sufficiently large constant determines its sign with bounded error by Chebyshev's inequality. A fixed logarithmic cutoff ensures polynomial time on every input. The Sipser–Gács–Lautemann shift-cover argument applies on the two promised regions. After amplification with $m$ random bits, the accepting seeds have density at least $1-1/(4m)$ on YES and at most $1/(4m)$ on NO. Some $2m$ shifts cover the cube on YES by the union bound over all seeds. On NO their union has density at most one half. Existence of shifts covering every seed is an existential then universal polynomial predicate. If P = NP, the inner universal question and then the outer existential question are decidable in polynomial time. This extends the conditional range to logarithmic $d$. For linear $d$ the sampling guarantee is exponential.

There is no known general implication from P = NP to P = BQP. Aaronson, Ingram and Kretschmer construct an oracle relative to which P = NP while BQP differs from P. This rules out a proof of that implication that works unchanged for every shared oracle. It leaves open the ordinary unrelativized question.

## 7. Checks and context

Run `python cancellation_budget_checks.py` with assertions enabled. The standalone solver defaults to 2,048 declared variables, 10,000 rank tests and 4,096 quadratic sums. A resource limit gives UNRESOLVED. The theoretical bound assumes sufficiently scaled limits.

* The matrix step passed 4,090 pairs of alternating matrices through dimension four with nonzero second matrix. The full inequality and returned plans were checked on 400 random small polynomials. A dense 14-bit case certified squared bias at most $63/1024$ after 40 rank tests.
* The pass matched all 1,650 earlier circuit labels with a 512-sum cap and no fallback. Of these, 252 were YES, 405 NO and 993 GAP. Exact evaluation or exact cancellation gave 1,611 probabilities. The remaining 39 were certified inside the gap by the bound. The largest executed plan used 256 quadratic sums.
* The 32-link guarded chain scheduled $2^{44}$ sums after pruning. The cap stopped evaluation before those sums ran. The separate guard pass handled both labels. This is a comparison of representations and is not a runtime ratio.

Related work on the structure of biased cubics includes [Haramaty and Shpilka](https://eccc.weizmann.ac.il/report/2009/080/). Sections 1–5 give a self-contained algorithm and proof for this compiler. No claim of priority is intended. For the complexity discussion see [Lautemann, BPP and the polynomial hierarchy](https://doi.org/10.1016/0020-0190(83)90044-3) and [Aaronson, Ingram and Kretschmer, The Acrobatics of BQP](https://eccc.weizmann.ac.il/report/2021/164/).
