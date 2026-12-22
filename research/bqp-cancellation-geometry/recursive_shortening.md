# How far can we shorten a chain before the winner becomes hard to see?

[Previous aggregate bound](collective_influence.md) · [Code](recursive_shortening.py) · [Checks](recursive_shortening_checks.py) · [Results](recursive_shortening_checks.log)

**Follow-up.** [A compiler for nested controls](function_compiler.md) reads the native gates of the hidden pair and discovers a two-case transfer rule at every internal boundary.

**Result.** Repeated uniform thinning has polynomial bookkeeping cost. There is a separate cost for extracting the answer from the shortened chains. If the only information available is scalar signs of short products with inverse-polynomial additive accuracy, the best worst-case maximum length is of order $m/\log m$. This remains true if the queries can repeat tests, reorder them or depend on earlier answers.

For 256 tests we can certify the winner using one weighted sum over ten lengths through 62. A second logarithmic reduction in length for growing inputs would force superpolynomial amplification in the worst case. Reading the gate structure or computing a shared aggregate directly falls outside this lower bound.

## 1. Pooling every repeated length

Use the real orthogonal projections and unit input of the [private-mask model](projection_influence.md). The sign $s=\langle v,P_m\cdots P_1v\rangle=1-2p$ is at least $1/3$ for NO or at most $-1/3$ for YES, before an output complement. Write $b_j$ for the mean sign of a uniformly chosen ordered subchain of length $j$, including $b_0=1$. Only the full chain is promised.

Choose a uniform $n$-subset and then a uniform $j$-subset within it. Each fixed $j$-subset occurs with probability

$$
\frac{\binom{m-j}{n-j}}{\binom mn\binom nj}=\frac1{\binom mj}.
$$

Suppose each length $n$ has a fixed rule with weights $w_{nj}$ on lengths $j<n$ and error at most $e_n$ for **every** chain of that length. Averaging the rule gives $|b_n-\sum_{j<n}w_{nj}b_j|\le e_n$.

Start with $c_m=1$ and other coefficients zero. Visit lengths in decreasing order. When replacing length $n$, add $c_n w_{nj}$ to each $c_j$ and then clear $c_n$. Charge $|c_n|e_n$ using its value just before clearing. Opposite contributions to that length have already cancelled. The sum of charges bounds the final error by telescoping. A terminal uncertainty $\epsilon_j$ adds $|c_j|\epsilon_j$, or we can use an error bound for the whole terminal sum.

This takes at most $O(m^2)$ arithmetic updates for supplied rules. For rational rules of polynomial bit size, a product of the per-row common denominators suffices for all paths, since no path visits a row twice. Path counts are at most exponential and their logarithms are polynomial. This gives polynomial bit cost for the bookkeeping. Computing the terminal means is a separate problem. Subset-dependent rules need their own justification for pooling.

## 2. One error check for the entire calculation

The local charges can be very loose. We can check any proposed final weights directly, even if no intermediate approximation was accurate.

Write the [disk polynomial](collective_influence.md) as

$$
F(z)=\langle v,\prod_{i=m}^1(P_i+z(I-P_i))v\rangle
=\sum_{t=0}^m a_t z^t
=\sum_{j=0}^m \binom mj b_j (1-z)^j z^{m-j}.
$$

On the unit circle each factor preserves norm. Averaging $|F|^2$ over the circle gives $\sum_t |a_t|^2\le1$. The binomial expansion of $z^t=z^t(z+(1-z))^{m-t}$ gives the change of basis

$$
b_j=\sum_t A_{tj}a_t,\qquad A_{tj}=\frac{\binom{m-t}j}{\binom mj}.
$$

These basis polynomials are independent by their distinct orders of vanishing at zero. Since $s=a_0$, Cauchy-Schwarz gives the certificate

$$
\left|s-\sum_j w_j b_j\right|^2
\le \sum_{t=0}^m\left(\mathbf 1_{t=0}-\sum_j A_{tj} w_j\right)^2.
$$

Everything on the right depends only on lengths and weights. The code minimizes it over selected columns by rational least squares, rounds the weights to dyadic numbers and verifies the rounded result exactly. The columns have distinct degrees as polynomials in $t$, so the normal equations are nonsingular. The matrix has only $m+1$ rows. Integer binomial entries and determinants of polynomial bit size suffice after clearing the column denominators.

**A worked reduction.** For $m=256$ the default interpolation used once goes through 115 with error at most 0.200. Replacing every length above 62 by the same default rule for that length gives a sum of charges above 177. The new check on those merged weights gives a radius above 30. Both bounds are vacuous. Neither measures the true error.

Refit instead on lengths $0,2,7,15,26,36,46,55,60,62$. These are rounded points spaced more densely near both endpoints. The [log](recursive_shortening_checks.log) gives the ten integer numerators over $2^{24}$. The verified radius is below **0.260**. Adding $1/16$ of uncertainty in the one weighted sum still leaves the total below $1/3$. This works for every 256-test chain in the model. The coefficient one-norm is about 47,016, so separately estimating the means could be costly.

## 3. An upper bound for a specified length budget

For any integer $16\sqrt m\le L\le m$, there is a circuit-independent linear estimate from $b_0,\ldots,b_L$ with error at most $e^{-3/2}+1/32$ and coefficient one-norm $\exp(O(m/L))$.

Use the [interpolation proof](collective_influence.md) with $k=\lceil12m/L\rceil$ instead of the default and retention probabilities $3i/(k(k+1))$ for $1\le i\le k$. The interpolation error is at most $e^{-3/2}$ and the one-norm is at most $k8^k$. The log of the upper bound on the discarded absolute weight is

$$
\log k+3k\log 2+3m/k-L\log 2\le-0.28L.
$$

Indeed $k\le13m/L\le13L/256$, $3m/k\le L/4$ and $\log k\le k$. Since $L\ge256$, this discards less than $1/32$. The rational code may certify a shorter cutoff.

At $L$ of order $m/\log m$ the norm $W$ is polynomial. Individual means accurate to $1/(16W)$ suffice. With a bounded unbiased sign sampler one can instead sample length $j$ with probability $|w_j|/W$, then a uniform subset, and multiply its sample by $W\operatorname{sgn}(w_j)$. The variance is at most $W^2$, giving polynomial sample count for constant confidence. This presumes access to samples for unpromised subchains.

## 4. Why short scalar answers lose the signal

A word $u$ lists projection indices, in any order and with repetitions allowed. Write $s_b(u)$ for its scalar overlap with the input in circuit $b$. For every $d\ge1$ there are two promised circuits on opposite sides with $m\le78d^2$ tests such that, simultaneously for every word of length at most $L>0$,

$$
|s_0(u)-s_1(u)|\le \delta_L=2\exp(-2d^2/L).
$$

The difference is exactly zero when $L\le2d$. This statement concerns scalar overlaps. The final vectors of the two words need not agree once the middle can be reached.

### The pair

Use the [conditional links construction, section 4](influence_space.md). An inactive link has all-zero label. Its orthogonal complement is active. Tests on link $i$ are enabled by activity on link $i-1$, with the first link unconditional. Run $d$ such blocks, twelve middle tests, then the reversed link tests. Version zero has identity middle tests. Version one performs a turn on a fresh register only when link $d$ is active. Both start from the same all-inactive input.

For completeness, take the least power of two $K\ge8d$, $r=1-1/K^2$, $t_0=1$, $t_1=r$, $t_j=r(2t_{j-1}-t_{j-2})$. Each block uses the first $j\le2K$ with $t_j^2\le r^j/K^2$ and one final projection off the zero label. The cited construction gives squared transfer $R=r^j-t_j^2$ and $R^d\ge5/8$. The twelve-test turn has scalar $T=-92753859375/137438953472$. The full signs are $R^d$ and $TR^d<-1/3$. There are $2d(j+1)+12\le78d^2$ tests and polynomially many native gates. We work on the invariant subspace with scratch returned clean.

### A distance of twice the number of links

Group basis states by the furthest active link $a\in\{0,\ldots,d\}$, with zero meaning none. A test on link $i$ can couple only layers $i-1$ and $i$. If a later link is active its index remains unchanged. If there is no later active link, changing activity on link $i$ requires the preceding link to be active.

For each test take the direct sum of its two versions. Change coordinates on the two copies to their normalized sum and difference. Assign height $a$ to layer $a$ in the sum copy and height $2d-a$ to it in the difference copy. The common link tests act separately on both copies. Each middle test can mix the copies only at layer $d$, where the heights coincide. With $v_+$ and $v_-$ the input in the sum and difference coordinates and $M(u)$ the resulting product,

$$
\langle v_-,M(u)v_+\rangle=(s_0(u)-s_1(u))/2.
$$

A nonzero contribution must move from height 0 to $2d$ and use a middle test. This needs at least $2d+1$ steps.

### Bound on the size of every longer contribution

Let $D$ multiply height $a$ by $e^{\lambda a}$ for $\lambda\ge0$. For every test $P$ in the doubled construction,

$$
\|DPD^{-1}\|\le\cosh\lambda.
$$

A block confined to one height is unchanged. In a block on adjacent heights, remove a common scalar from $D$ and let $H$ project onto the higher layer. Write $P=UU^*$ with $U$ an isometry onto its range. Put $C=U^*HU$, so $0\le C\le I$. The Gram matrices of $DU$ and $D^{-1}U$ are $I+(e^{2\lambda}-1)C$ and $I+(e^{-2\lambda}-1)C$. In a common eigenbasis both sets of columns are separately orthogonal. Thus the squared norm of $(DU)(D^{-1}U)^*$ is at most the largest eigenvalue of their Gram product

$$
I+4\sinh^2(\lambda) C(I-C)\le \cosh^2(\lambda)I.
$$

Zero blocks also satisfy the bound. Applying this to the whole product yields

$$
\tfrac12 |s_0(u)-s_1(u)|
\le e^{-2d\lambda}\cosh^L\lambda
\le e^{-2d\lambda+L\lambda^2/2}.
$$

The last inequality follows by integrating $\tanh x\le x$ for $x\ge0$. Take $\lambda=2d/L$ to prove the claim. For $L>2d$ the code checks the sharper rational squared bound obtained from $e^{2\lambda}=(L+2d)/(L-2d)$ in the first inequality.

## 5. What this rules out

Suppose the solver sees only the length and answers to scalar word queries. It has no other input-dependent information. For all sufficiently large $m$ take $d=\lfloor\sqrt{m/78}\rfloor$ and pad both lists with identical identity tests. Then $d^2\ge m/312$ and $\delta_L\le 2e^{-m/(156L)}$. This applies to every word, so averaging cannot increase the difference.

- **Bounded errors.** With allowed additive error at least $\delta_L/2$, every query can receive the midpoint of the two true answers. The complete transcripts can be identical even for adaptive queries. No solver can reliably distinguish the two cases from such answers.
- **Independent samples.** Suppose each query returns a fresh sign in $\{-1,1\}$ with the requested mean. Until two runs diverge, use the same algorithm randomness and the same uniform threshold for the two draws. They diverge at a step with probability at most $\delta_L/2$. After $q$ draws the output probabilities differ by at most $q\delta_L/2$. Success at least $2/3$ on each case requires $q\ge2/(3\delta_L)$.
- **Linear estimates.** Any fixed affine combination accurate within $1/3$ on both inputs must change by at least $5/8+1/3-2/3=7/24$. Its coefficient one-norm after every cancellation is therefore at least $7/(24\delta_L)$. When the answers agree exactly, no such estimate exists.

Sections 3 and 5 match up to constants in the exponent for $16\sqrt m\le L\le m$ as $m/L$ grows. Reducing to order $m/\log m$ permits polynomial amplification. Reducing again to order $m/(\log m)^2$ forces at least $\exp(\Omega((\log m)^2))$ amplification or sample cost in the respective models. More generally any $L=o(m/\log m)$ defeats inverse-polynomial worst-case accuracy.

**Scope.** This does not prove a superpolynomial runtime for a gate algorithm. Very small errors can still be written with polynomially many bits. Exact arithmetic, gate-dependent information, shared errors in a directly contracted sum and [aggregate vector computations](projection_rounds.md) are outside the scalar oracle argument. The pair itself illustrates the distinction. From its construction we can evaluate the long transfer using the short recurrence for $t_j$ and a power of $R$.

## 6. Reproduction

Run `python recursive_shortening_checks.py` in this directory. The checks enumerate nested subsets for a small signed rule, test the merged bounds on rotating lines, verify the ten rounded weights by an exact rational inequality and simulate both circuits on each register's invariant plane. They include the first distinguishable word of length $2d+1$, all one-position deletions of that word, ordered subchains and random words with repetitions for $d=1,2,3,4$. The family-wide claims follow from the proofs above.
