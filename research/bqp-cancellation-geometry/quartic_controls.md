# Cancellation or a short list of controls

[Previous network bound](network_compiler.md) · [Control search](quartic_controls.py) · [Hidden products](quadratic_peel.py) · [Checks](quartic_controls_checks.py) · [Run log](quartic_controls_checks.log)

Next · [How much cancellation does amplification require?](history_balance.md)

**Theorem.** Consider a check-free task with sign $s=2^d\mathbb E_x(-1)^{P(x)}$, where the bits are uniform and $P$ is an explicit Boolean polynomial of degree at most four. For the quartic part $T$, fix two distinct input directions $e_i,e_j$ from the coordinate basis. The remaining two slots of its fourth difference give an alternating binary matrix $T(e_i,e_j,\cdot,\cdot)$. Call the maximum of these matrix ranks the **maximum pair rank**, zero for the zero form.

Suppose that for some constants $k,R$ we have

$$
P=S+\sum_{i=1}^k A_i B_i,\qquad
\deg A_i,\deg B_i\le2,\qquad
\text{maximum pair rank of } S_4\le R.
$$

The factors are unknown. They may overlap arbitrarily. There is no restriction on the lower-degree terms of $S$. With a constant upper bound on $d$, the algorithm below deterministically encloses the sign with radius at most $1/4$ in polynomial time. It takes an upper bound on $k$ and needs no decomposition or value of $R$. The constants can be very large. The guarantee assumes the practical caps are removed.

At the root $s=1-2p$. The promised regions $s\ge1/3$ and $s\le-1/3$ are separated by $2/3$, so this interval determines the promised winner. Some intervals give only a promise-dependent answer. The algorithm makes no promise assumption about intermediate tasks.

**Scope.** A bit can appear in arbitrarily many terms, and products need no disjoint pair structure. For example $g\sum_i a_i b_i c_i$ has maximum pair rank two on disjoint triples. The theorem allows arbitrary cubic terms on top of that expression. The pair-rank assumption uses the displayed coordinates. No bound on the required parameters has been established for all promised gate lists.

## 1. First handle bounded pair rank directly

For now take $k=0$. Write $b(P)=\mathbb E(-1)^P$ and set $\epsilon=2^{-\max(d,0)}/4$. We will prove either $|b(P)|\le\epsilon$ or produce a bounded number of linear forms whose joint restriction removes degree four on **every** assignment. The proof uses the [cubic cancellation algorithm](cancellation_budget.md) twice. At fixed squared threshold $\tau>0$ it either bounds squared bias strictly below $\tau$ or returns at most $A(\tau)$ linear cuts reducing a cubic to quadratics in polynomial time. The bound depends only on $\tau$. The small-bias certificate uses only the cubic part and holds for all lower terms.

### Find directions whose derivatives can be controlled

For a subspace $H$ of shifts, averaging the sign over $H$ and applying the mean-square inequality gives

$$
b(P)^2\le\mathbb E_{v\in H} b(D_vP),\qquad D_vP(x)=P(x+v)+P(x).
$$

Set $\delta=\epsilon^2/2$ and choose the least $h$ with $2^{-h}\le\delta$. The cubic part of $D_vP$ is contraction of $T$ by $v$.

Start with an empty list of exceptional coordinate directions. For each new coordinate $e$, try $e+u$ for every $u$ in their span. Run the cubic planner at squared threshold $\delta^2$ on each contraction. If a short list is returned, keep that corrected coordinate. If every trial certifies small bias, add $e$ to the exceptional list. Every nonzero vector of the enlarged span has a certified small derivative, by induction on the list.

At $h$ exceptional directions the inequality gives $b(P)^2\le 2^{-h}+\delta\le\epsilon^2$. Otherwise the corrected coordinates span a subspace of codimension below $h$. One linear equation per exceptional coordinate expresses it in terms of the other coordinates. Restrict to that subspace for planning and save the equations as controls. Bits absent from $T$ are already good. Each corrected coordinate has weight at most $h$. There are at most $m2^h$ trials on $m$ bits. The code also tries a single common factor of $T$ first by the same witness construction as the [cubic parity test](joint_compiler.md), with 15 possible nonzero settings on one quartet. Any successful suggestion is verified by substitution.

### Why the remaining derivatives use few directions

Let $v$ be a kept direction and $C=T(v,\cdot,\cdot,\cdot)$. Its short cubic list cuts out a subspace $W$ of codimension $a\le A(\delta^2)$ on which $C$ vanishes on triples. Choose $a$ coordinate axes $p_i$ complementary to $W$ by taking pivot positions of the equations. The matrix $C(p_i,\cdot,\cdot)$ has rank at most $hR$, since it is a sum of at most $h$ coordinate-pair contractions.

A direction in $W$ killed by all these matrices is in the radical of $C$. Indeed, on the other two arguments from $W$ the value vanishes by definition, and any pivot argument makes it vanish by the matrix condition. Thus the span of the linear forms $C(x,y,\cdot)$ has dimension at most

$$
L=A(\delta^2)(1+hR).
$$

Restriction cannot enlarge this dimension. This is where the pair-rank assumption pays for the controls. Short cubic lists alone do not bound the ranks of the matrices behind them.

### Build independent four-dimensional blocks

Work on the current planning subspace, using only the top form. Select any surviving quartet of basis directions with coefficient one. On their four-dimensional span $U$ the form is the nonzero volume form. For each of the four directions $v$ compute the span of $T(v,x,y,\cdot)$ over the current space by binary elimination. Restrict the next space to the common kernel of all these linear forms. Save a basis of the equations as further controls.

Every term mixing $U$ and the next space in the four slots vanishes. Their intersection is zero, since the volume form on $U$ has zero radical. Repeating this constructs a direct sum of volume forms on the selected blocks, even if the original monomials overlap. The compiler never needs the lower terms to split.

**Cost.** After $c$ additional cuts in the corrected coordinates, every free axis of the echelon parameterization lifts to at most $c+1$ corrected coordinates. Its derivative therefore uses at most $(c+1)L$ linear forms. A new block changes $c$ to at most $c+4(c+1)L$. After $j$ such cuts of whole blocks, $c\le(1+4L)^j-1$. These bounds are deliberately conservative. The code removes redundant controls and also tries a cheaper coordinate cover, verifying the resulting list on the original top form.

### Why enough blocks force cancellation

For any subspace $U_*$, apply the shift inequality twice with an intervening mean-square bound. The second difference of a quartic is quadratic. Its polar matrix is $T(v,w,\cdot,\cdot)$, so

$$
|b(P)|^4\le\mathbb E_{v,w\in U_*} b(D_wD_vP)
\le \mathbb E_{v,w\in U_*} 2^{-\operatorname{rank}T(v,w,\cdot,\cdot)/2}.
$$

Use the span of the selected blocks. Restricting the last two arguments to that span can only lower the rank. It now adds over blocks. On one block two uniform directions are independent in $15\cdot14$ of the 256 ordered pairs. The contracted matrix then has rank two, as seen by extending the pair to a basis. Otherwise it has rank zero. Thus for $j$ blocks,

$$
\boxed{|b(P)|^4\le(151/256)^j.}
$$

The bound holds for arbitrary cubic, quadratic, linear and constant terms. It uses independence of the chosen **shifts**, with no assumption that the original phase factors into independent functions.

Stop at the first $J$ for which this bound is at most $\epsilon^4$. For $d\le0$ this takes 11 blocks. If the top form vanishes earlier, the number of controls is bounded by $h-1+(1+4L)^{J-1}-1$. All affine translates have the same top part. Evaluate the actual cubic on each slice using the earlier planner with threshold $\epsilon^2$. Use zero with radius $\epsilon$ on a small-bias slice and an exact quadratic-sum evaluation otherwise. Average with the original slice weights. The radius stays at most $\epsilon$ before multiplying by $2^d$.

This charges discovery, including failures, plus every evaluated branch. For fixed $d,R$ the number of slices is bounded independently of input size, and each operation uses polynomial bit work. In fact with $d\le0$ and no product removal, the displayed estimate still gives polynomial work for $R=O((\log m)^{1/10})$. As an optional preprocessing step, `rank_limit` takes both endpoints of a maximal matching of pairs exceeding that rank. Their deletion covers every such pair. On the remaining axes the matrices are restrictions of the originals. These extra control bits must also be paid for, and are unnecessary for the theorem.

## 2. Discover hidden quadratic products before applying the bound

This section explains why the theorem still works when up to $k$ unknown products hide the low-rank remainder. It is sufficient to reduce the maximum pair rank to **some** function of $k,R$. The algorithm need not find the original factors or their minimum number.

Use exterior multiplication for the highest-degree coefficients, since repeated bits lower Boolean degree. Identify a quadratic part with its alternating matrix. For a pair of positions $p$, let $M_p$ be the pair contraction of $T$. A single product $A\wedge B$ contributes

$$
A[p]B+B[p]A+E_p,\qquad \operatorname{rank}E_p\le4.
$$

The four cross terms are two alternating outer-product pairs of rows of $A,B$. This follows by assigning the two fixed positions to the factors in all ways. Rank distance between two quadratic parts means rank of their binary sum.

### Learn a short list of quadratic forms

By eliminating the alternating coefficient matrix on the span of the unknown factors in the hypothesized decomposition, we can assume the $2k'$ contributing quadratic parts $F_i$ are linearly independent, with $k'\le k$. This is only for the proof. Exterior squares vanish, and the same pairing elimination as in the [network argument](network_compiler.md) applies.

Every $M_p$ is within rank $c=R+4k$ of the corresponding combination of the $F_i$. Those combinations span the factor space because the coefficient rows of independent $F_i$ have full column rank, and exchanging partners is invertible.

Greedily add a column $M_p$ to a list $Q$ only if its distance from the current binary span exceeds a trial radius. Restart if the list would exceed $2k$ elements. Try radii $0,1,2,4,\ldots$. At radius $(2k+1)c$ or larger there cannot be $2k+1$ selected columns. Their associated combinations would be dependent, making the last member of some dependence within rank $(2k+1)c$ of earlier members. Hence the first successful radius $H$ is bounded in terms of $k,R$.

Every $F_i$ is now within rank $a=2k(c+H)$ of the span of $Q$, since at most $2k$ associated combinations suffice to express it. This assertion continues to hold with an updated bound after deleting a weak direction as described below.

### Decode the correction or shorten the list

Let $t=|Q|$. Replace each $F_i$ in the existence proof by its approximation in the span plus an error of rank at most $a$. Expanding gives

$$
T=S'+\sum_{i<j}D_{ij}Q_i\wedge Q_j+\sum_i Q_i\wedge L_i.
$$

Here $D$ is alternating, each $L_i$ has rank at most $2ka$, and $S'$ has maximum pair rank at most $B=R+k(2a+4)$. The latter absorbs products of two errors by the contraction identity. Applying that identity once more gives

$$
M_p=\sum_i \alpha_i[p]Q_i+N_p,\quad
\alpha_i=L_i+\sum_j D_{ij}Q_j,\quad
\operatorname{rank}N_p\le K=B+t(2ka+4)+4\binom t2.
$$

If every nonzero combination of $Q$ has rank above $2K$, the unique nearest combination to each column gives exactly the displayed coefficients. This includes zero columns, which need no scanning. Collect them into the quadratics $\alpha_i$. In $\sum_i Q_i\wedge\alpha_i$ the terms from $D$ occur twice and vanish. Enumerating the $2^{\binom t2}$ possible extra alternating corrections therefore includes one leaving exactly $S'$. Each correction can be folded into the second factors of at most $t$ products.

The code does not need $a,B,K$ or a separation oracle. It tries nearest decoding and all corrections, verifies the actual residual rank, then deletes one basis element occurring in a minimum-rank nonzero combination and repeats. If the separation condition failed, that combination had rank at most $2K$, so every earlier approximation is still available with $a$ increased to $a+2K$. There are at most $2k$ deletions. At the first separated stage the desired rank bound is attained. If all directions disappear, the empty list itself meets the updated bound. Keeping the best observed residual is therefore sufficient. Early stopping at residual rank zero is always safe.

All searches here cost a function of $k,R$ times polynomial work. The practical trial cap can stop the search. An arbitrary, even incorrect, guess about the source of a product cannot falsify an answer because the code recomputes the remainder by actual Boolean multiplication, including all lower terms.

### Charge the error after changing representation

With $t'$ extracted products, iterate the [four-sum identity](product_compiler.md). There are $4^{t'}$ terms with coefficients $\pm2^{-t'}$. Equivalently take a signed average of $4^{t'}$ calls at exponent $d+t'$. Each call has the same residual quartic part. Negate intervals by reversing endpoints where required. The final radius stays at most $1/4$. Using the old exponent inside these calls could invalidate the result. Since $t'\le2k$ and the residual pair rank is bounded in terms of $k,R$, the first part proves the promised polynomial bound.

## 3. Reproduction and limits

Run `python quartic_controls_checks.py` in this directory. For the full mathematical pass on the previous obstruction use

```python
from product_compiler_checks import circuit
from quartic_controls import solve

answer = solve(*circuit(20, extra=True), products=1, variables=None,
               cap=None, sums=None, trials=None, terms=None)
print(answer["label"], answer["discovery"], answer["interval"])
```

The standalone gate entry point requires the existing declaration and full triangular substitution to yield a check-free phase through degree four. The default `products=0` runs the linear-control pass alone. With product discovery enabled, the term limit is 256 and the discovery trial limit is 10,000. Per signed term, defaults limit derivative trials and individual cubic rank searches to 10,000 each, control slices and total quadratic sums to 65,536 each. The declaration limit is 2,048 variables. Stops give an explicit unresolved result. Only `promise_label` depends on assuming the gap promise.

The [recorded run](quartic_controls_checks.log) includes 126 random phases, shifts of scale, hidden controls, both cancellation routes and explicit stops. For two products with overlapping bits and a residual quartet on 52 bits, a separate convolution verified the exact signed mean. The compiler actually used four products and 768 quadratic sums. On the original panel the standalone default gave 1,073 unconditional classifications and 577 abstentions. Earlier entry points are unchanged.

**What remains open.** A large exponent can amplify a tiny bias. For example, eleven isolated quartets have bias $(7/8)^{11}$. At unit scale the block test certifies GAP, while doubling that bias exceeds $1/3$. This is an algebraic scale test. The [guarded chain](cancellation_budget.md) provides actual gate lists with growing exponent in the earlier joint representation. Also, the [product example](product_compiler.md) needs linearly many parity cuts even on promised inputs when product removal is forbidden. The new theorem does not supply a uniform bound on the number of hidden products, residual pair rank, remaining checks or scale across all promised circuits. A universal polynomial-progress theorem and P versus BQP remain open.
