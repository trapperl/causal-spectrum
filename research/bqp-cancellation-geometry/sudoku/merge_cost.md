# The cost of forcing one quadratic basis

[Greedy reachability and the limit of arbitrary refits](greedy_reach.md) · [Checks](greedy_reach_checks.py)

[Checks](merge_cost_checks.py) · [Change of coordinates](quadratic_basis.md) · [Parity bound and signed construction](parity_cost.md)

**Research draft.** Two different questions arose from the previous proof. Does the product in its merging step reflect a real representation cost? Can this cost lower-bound the size of an unrestricted certificate? The first answer is yes in the worst case. For the second, the project already supplies a counterexample to a polynomial comparison. All asymptotic statements about the graph inputs below use the earlier [signed-average argument](parity_cost_proof.md). The two-list lower bound is independent of that argument.

## 1. A product lower bound even for one aggregate vector

Use mean-square normalization on $2h$ bits. For a binary quadratic $Q$, write $\chi_Q=(-1)^Q$ and use the orthonormal basis

$$
\mathcal B_Q=\{\chi_Q(x)(-1)^{a\cdot x}:a\in\mathbb F_2^{2h}\}.
$$

Affine changes to $Q$ only permute or negate these vectors. A list in one basis pays for the number of retained coordinates, with arbitrary weights. Put $u=2^h$.

**Theorem.** For every $h\ge1$ there are two sums $A,B$ of $u$ distinct basis vectors each, with coefficients of magnitude one, from bases with polar rank distance $2h$. Their sum $G=A+B$ satisfies

$$
\|G-H\|_2^2\le \tfrac18\|G\|_2^2
\quad\Longrightarrow\quad
w>u^2/1792
$$

for every $H$ supported on $w$ coordinates of **any one** quadratic basis. Thus $\Theta(u^2)$ coordinates can be necessary and always suffice in this dimension. The basis can be chosen after seeing the combined vector. The original columns, labels and weights need not be preserved. The two starting widths satisfy $2^{2h}=u\cdot u$, at the scale of the [previous merge rule](quadratic_basis.md#4-merging-nearby-quadratic-bases).

### Construction

Identify the masks with two copies of the binary field of size $u$ using a binary basis. Use the same mask set for each sum,

$$
S=\{(z,z^3):z\in\mathbb F_{2^h}\}.
$$

Every nonzero difference in $S$ occurs in at most two ordered pairs. Fix the first difference $a\ne0$. The second difference is $az^2+a^2z+a^3$, which takes any specified value at most twice. In characteristic two a difference is also a sum.

Take $A=\sum_{s\in S}(-1)^{s\cdot x}$ and $B=\pm\chi_Q A$, where $Q(x)=\sum_{i=1}^h x_i x_{i+h}$ over the binary field. Choose the global sign so that $\langle A,B\rangle\ge0$. Both squared norms are $u$ and $\|G\|^2\ge2u$. The polar matrix of $Q$ has full rank.

### Spread of the more distant sum

For a proposed basis $\mathcal B_R$, at least one of the two polar distances is $r\ge h$, by subadditivity of matrix rank. Call the more distant sum $D$. For its coefficient vector $c$ in that basis we claim

$$
\sum_b |c_b|^4\le7.
$$

Let $P$ be the difference of the corresponding quadratic polynomials and set $L=2^r$. The normalized Walsh coefficients $K$ of $\chi_P$ are supported on a translate $\lambda+M$ of an $r$-space and have magnitude $L^{-1/2}$ there. Their signs are quadratic on the translate. These statements follow by [eliminating pairs](quadratic_basis.md#2-one-projection-per-failure), adjusting from the orthogonal Walsh transform to mean normalization.

The coordinates of $D$ are sums of the translates $K(b+s)$, up to the global sign. Group $S$ by cosets of $M$. Different groups occupy disjoint output cosets. Within one group of size $a$, choose a reference mask $s_0$ and write $s=s_0+t$ with $t\in M$. In output coordinates $z\in M$ the sign of $K(\lambda+z+t)$ is a common sign in $z$ times a constant sign in $t$ times a character of $z$. Its character label is linear in $t$ by polarization. This linear map on $M$ is injective. Indeed all $L$ translates indexed by $t\in M$ are orthogonal, being Walsh transforms of the orthonormal functions $\chi_P(x)(-1)^{t\cdot x}$ with the appropriate normalization.

The character labels therefore inherit the two-ordered-pair property. In the fourth moment, surviving ordered quadruples have first-pair sum equal to second-pair sum. Zero contributes $a^2$ quadruples and nonzero sums contribute at most $2a(a-1)$. Even allowing arbitrary unit signs, the group's contribution to the sum of fourth powers is at most $3a^2/L$.

Across groups $\sum a^2$ counts ordered pairs in $S$ whose difference belongs to $M$. There are $u$ diagonal pairs and at most $2(L-1)$ others. Keeping the subtraction in the quadruple count yields

$$
\sum_b |c_b|^4\le \frac{\sum(3a^2-2a)}L
\le\frac{u+6(L-1)}L\le7
$$

because $L\ge u$. This proves the claim.

### Why the other sum cannot cancel the bound

Let $E$ project onto the $w$ retained coordinates. Cauchy–Schwarz gives $\|ED\|\le(7w)^{1/4}$. The other sum has norm $\sqrt u$. Since projection is the best fit on those coordinates,

$$
\sqrt{7u/4}\le \sqrt{7/8}\,\|G\|
\le\|EG\|\le\sqrt u+(7w)^{1/4}.
$$

Now $\sqrt{7/4}>1+1/4$, which proves the stated bound. No lower bound on individual output coefficients was required.

This example is a lower bound for a general operation on two sums. It does not assert that any particular impossible input forces these two sums as an intermediate step. The next result addresses whole certificates.

## 2. Exponential separation on the project's actual impossible systems

Write $P(I)$ for the least number of labelled ordinary Fourier positions in any successful fit $\sum_i F_i$, with $F_i=g_iF_i$ and total squared error below one in **unnormalized** units. Count positions after all cancellation within each check. We allow arbitrary coefficients. The [binary graph construction](parity_cost.md#2-a-construction-that-beats-the-parity-count-exactly) has both

$$
s(I)=O(n),\qquad P(I)\ge2^{cn}
$$

for a fixed $c>0$ and arbitrarily large $n$, by the earlier proof. The first inequality uses a running quadratic sign and disjoint affine pieces within each failed vertex. The second applies to every fit on those same inputs.

**Theorem.** In the previous [transformed representation](quadratic_basis.md), suppose that after arbitrary cancellation all transformed check contributions are expressed using a **single** quadratic basis with $w$ labelled positions in total. Then

$$
P(I)\le w(w+1).
$$

This is valid for every impossible input and every permitted twist. If positions are shared across $m$ labels and counted only once, the bound becomes $m w(w+1)$ for that accounting convention.

**Proof.** As before, extend to $N=n+(n\bmod 2)$, let $h_0=2^{N-n}\le2$, and use $L_T f=W(\chi_T f)$ with nonsingular twist $T$. The target $t=L_T1$ is a full quadratic sign. Require each transformed contribution to be fixed by the corresponding failure projection and their sum to have error below $h_0$. The previous construction gives exactly these properties.

Use the unnormalized squared norm and orthonormal basis vectors $2^{-N/2}\chi_R\chi_a$. If the polar distance from $R$ to the target is $e$, the target occupies $2^e$ positions, each with squared mass $2^{N-e}\ge1$. Every position missing from the union of the check lists contributes at least one unit of error. Since the total is strictly below $h_0\le2$, at most one can be missing. Hence $2^e\le w+1$.

Convert each retained coordinate to the target basis. It expands into exactly $2^e$ coordinates there. Inverting $L_T$ sends a modulated target sign to an affine sign, since translating the quadratic twist and multiplying by the original twist takes a first difference. The inverse check contributions are supported on their named failures by the projection property. Keep the cheaper slice on odd inputs. This gives error below one and at most $w(w+1)$ labelled Fourier positions. With shared storage, count at most $mw$ occurrences before conversion and use the same union bound on $e$.

**Consequence.** On the binary graph family, even the best common quadratic basis costs $2^{\Omega(n)}$ positions, while a mixed list costs only $O(n)$. This also covers using one polar form **before** applying the four-shift projections, because those projections increase the labelled count by at most four and preserve the polar form. It leaves the original mixed-basis representation intact. In particular, any proof that requires a final small common basis while retaining the failure labels would exclude a known short certificate and all its possible replacements on these inputs.

## 3. A test that does not require any basis change

There is also a direct obstruction in the original variables. Let $F=\sum_i F_i$, with $F_i=g_iF_i$ as above, and suppose even the weaker condition $\sum_x(1-|F(x)|)^2<1$ holds. Each $|F(x)|<2$. Form the labelled functions

$$
B_i=F_i\overline F,\qquad \sum_i B_i=|F|^2 .
$$

They retain their failure labels and have total squared error below nine, by factoring $1-|F|^2$. The [signed-average proof, Sections 3–5](parity_cost_proof.md) still forces exponentially many labelled Fourier positions for these functions on the binary graph family. Indeed its functional norm in unnormalized units tends to zero exponentially. Multiplying the norm by three still gives less than one half for all large sizes. A seed killing a sufficiently small exponential list of positions would then give value one on the residual, a contradiction. The same argument applies to the combined ternary family in that proof.

In particular, if every $F_i$ is one common unit-modulus function times a Fourier sum with $w_i$ positions, the common function cancels in $B_i$. Across labels there are at most $(\sum_i w_i)^2$ positions. Even an arbitrary shared phase on the original cube therefore requires exponentially many masks on those systems.

More generally write $F$ as $s$ individual weighted signed flats. For each ordered pair $j,k$ with nonempty intersection let $t_{jk}$ be the codimension of that intersection and $r_{jk}$ the polar rank of $Q_j+Q_k$ on its direction space. The product of the two columns, conjugating the second, has at most $2^{t_{jk}+r_{jk}}$ Fourier positions. Thus the following is **necessary** on the same hard inputs, even allowing arbitrary coefficients,

$$
\sum_{j,k:\,H_j^{\rm eff}\cap H_k^{\rm eff}\ne\varnothing}
 2^{t_{jk}+r_{jk}}\ge 2^{\Omega(n)}.
$$

The sum includes diagonal pairs. It allows a large codimension to pay the cost. It does not force two distinct, high-rank phases to interact. The conclusion concerns the complexity of expanding products into ordinary parities. Each product is still just one signed flat in the original representation.

## 4. Decision for the universal proof

Discard the requirement of a common final basis. A single common **coordinate transform** still works, since it permits many different quadratic parts. The explicit binary example already shows why a lower bound on expansion cost cannot serve as a lower bound on the mixed minimum. Neither theorem says that every possible iterative proof must pay a product at each step. The search for a universal bound on the number of mixed terms remains open.

## 5. A quantitative next test in the original representation

Let $P_s$ be the orthogonal projector onto the span of the $s$ chosen legal columns, $r=(I-P_s)1$, and $U_s=\|r\|^2$ in unnormalized units. For a proposed legal column $\phi$ put $v=(I-P_s)\phi$. For $v\ne0$, the exact fractional error drop on refitting is

$$
\frac{U_s-U_{s+1}}{U_s}=\frac{|\langle r,v\rangle|^2}{U_s\|v\|^2}.
$$

This quantity is computable for a proposed column by the [existing Gram calculation](rank_bridge.md). Maximization over all columns remains a separate problem.

**What follows from coverage alone.** On an impossible input, $\sum_i\|g_i r\|^2\ge U_s$, since each point fails at least one check. For some $i$ subtracting $g_i r$ reduces the error by at least $U_s/m$. The correction is a sum of at most $s+1$ legal columns, by multiplying the constant and each old column by $g_i$, intersecting supports. This yields a list of size at most $2s+1$. Repeating gives geometric error decay with potentially exponential list growth. A gain for a whole batch does not automatically imply a comparable gain for a single member. The columns may be nearly dependent.

**Sufficient lemma to try to prove or disprove.** Starting empty and always taking a maximum-drop column, with a fixed tie rule, does some fixed $0<\delta\le1$ and polynomial $K(n,m)\ge1$ guarantee a single-column fractional drop of at least

$$
\frac{1}{K(n,m)(s+1)^{1-\delta}}
$$

at each reached state with $U_s\ge1$ on impossible inputs? One can use lexicographic order of the finite column vectors with entries in $\{-1,0,1\}$ for the tie rule. If the lemma holds, $t$ steps while the threshold is unmet give

$$
U_t\le 2^n\exp(-t^\delta/K(n,m)),
$$

because each of the first $t$ inverse powers is at least $t^{\delta-1}$. This implies a polynomial bound on the minimum. The analogous harmonic estimate at $\delta=0$ only guarantees a logarithm in the exponent. A counterexample would close this particular sufficient route. It would not disprove polynomial existence. Even a positive result would still require an efficient way to find good columns for a polynomial-time solver.

## 6. Reproduction

Run `python -B -m sudoku.merge_cost_checks` from `research/bqp-cancellation-geometry`. The checks enumerate every polar matrix on two, four and six bits, find the best retained coordinates for the aggregate, and test fourth moments up through sixteen bits. These tests exercise the algebra. The asymptotic separation uses the earlier graph argument and needs independent mathematical review.
