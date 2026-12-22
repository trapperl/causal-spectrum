# When simultaneous parity cuts fail

[Previous work allowance](rewrite_budget.md) · [Compiler](product_compiler.py) · [Checks](product_compiler_checks.py) · [Run log](product_compiler_checks.log)

Next · [Minimum quadratic functions and a decision bound](network_compiler.md)

**The proposed progress lemma is false for the previous compiler.** Some promised gate lists reach a point where even free discovery of arbitrary simultaneous linear cuts cannot buy progress. Any unpooled parity tree reducing this phase to quadratics has exponentially many leaves in the number of data bits.

**A replacement theorem covers an entire class.** Given an explicit Boolean phase $P$ of degree at most four, with no remaining checks, define $Z(P)=\sum_x(-1)^{P(x)}$ on $m$ live bits. The following are deterministic polynomial-time guarantees with the practical limits removed.

* If $P=AB+R$ for polynomials $A,B,R$ of degree at most two, we can compute $Z(P)$ exactly without being given the factors.
* If only $A,B$ are quadratic or lower and $R$ can be cubic, we can enclose $2^{-m}Z(P)$ with radius at most $1/4$. This suffices at the root with scale exponent zero under the usual promise.

The new rule handles overlapping factors, lower terms and invertible affine changes of input coordinates. Its general worst-case constant is large. The guarantee concerns one product. General circuits can escape it.

## 1. How the compiler gets stuck

Take even $n\ge4$ and prepare $4n$ fair bits with H gates. Work over $\mathbb F_2$. Write

$$
A=\sum_{i=1}^n x_i y_i,\qquad B=\sum_{j=1}^n u_j v_j.
$$

For each ordered pair $(i,j)$, compute $x_i y_i$ and $u_j v_j$ into two clean scratch bits, toggle the output by their product and uncompute both scratches. On the diagonal use $x_i u_i$ and $y_i v_i$ instead. Each block takes five CCX gates. There is no wire holding either whole factor. The output is $AB$, optionally complemented by X. Each independent pair contributes mean sign $1/2$, so

$$
p=\Pr(AB=1)=\frac{(1-2^{-n})^2}{4}<\frac14.
$$

The complement has probability above $3/4$. Both are promised. The case without X has $4n+5n^2$ gates.

**Before substitution.** The [gate declaration](predictive_compiler.md) equates the two copies of every final data bit. Both paths then have the same products, so the product definitions identify their aliases and the output equality is redundant. The scratches finish at zero. The four families of distinct aliases $a_i,b_i,c_i,e_i$ represent $x_i y_i,u_i v_i,x_i u_i,y_i v_i$, respectively. Their defining quadratic monomials are independent. Every alias is coupled in the phase

$$
a^T(J+I)b+c^T e+\mathrm{flip},
$$

where $J$ is all ones. The initial exponent is $8n-4n=4n$. The [old terminal](cancellation_budget.md) introduces a multiplier per definition. The cubic part is the sum of each multiplier times its own data monomial. Its radical consists exactly of the alias directions. Contraction against a multiplier direction is detected by its unique data pair, and every data direction is detected by terms containing the corresponding multipliers.

On this radical the quadratic pairing is nonsingular since $(J+I)^2=I$ for even $n$. Summing the $4n$ aliases gives a factor $2^{2n}$ in the raw sum and a quadratic sign on the multipliers. Indeed, summing the first side of each paired block fixes the second side uniquely. Thus the normalized exponent falls to $2n$, and the cubic part on the quotient survives unchanged up to coordinates. Eliminating the radical in pairs gives the same conclusion. At each step a radical direction paired nontrivially with another radical direction fixes one such partner, leaving the quotient coordinates free. The remaining radical pairing is the nonsingular complement of the removed pair. This exceeds the old default exponent cutoff $\lfloor\sqrt{\mathrm{bitlength}(8n)}\rfloor$.

**The separate fallback cannot rescue large instances.** Its fixed parity list must kill the cubic part. Restrict to the $x_i,y_i$ and their $n$ corresponding multipliers. This leaves a sum of $n$ disjoint triples up to quadratic terms. A successful list of size $k$ would yield a subspace $H$ of codimension at most $k$ here on which the third difference $T$ vanishes on triples from $H$.

Projection of $H$ onto the first coordinate of each triple has dimension at least $n-k$. Set that many independent positions to one to find $w\in H$ active on at least $n-k$ triples. Each active triple contributes rank two to $T(w,\cdot,\cdot)$. The matrix vanishes on $H\times H$, hence has rank at most $2k$ by counting the rows and columns outside $H$. Thus $k\ge n/2$. The fallback's 512 sums cannot suffice for $n\ge20$. Even a polynomial budget for this fixed list eventually fails. A valid GAP certificate is impossible on these inputs.

**After substitution.** The old compiler inlines all triangular definitions together. This leaves $P=AB+\mathrm{flip}$, no checks and $d=0$. Both high-degree ranks are one, so the [allowance](rewrite_budget.md) is $W=(1+1+1)^2=9$. The available sign interval is $[-1,1]$.

Consider any nonempty affine slice of codimension $k<n$. Its direction space intersects each $2n$-bit half in dimension at least $2n-k>n$. The polar form of each factor is nonsingular on its own half. A subspace on which that pairing vanishes lies inside its orthogonal complement, so its dimension is at most $n$. Choose two directions in the first intersection paired to one by $A$, and two in the second paired to one by $B$. The fourth difference of $P$ on these four directions is the product of those pairings, one. Translation of the slice cannot change this.

Every batch fixing one to three independent parities therefore leaves **every** child at price nine. Four or more independent parities create at least sixteen children, each costing at least one. The rule charges $1+\sum W_{\rm child}$ before pooling. No nonempty batch fits. There are no definitions left to inline.

The same argument applies along every path of an adaptive parity tree. Before the degree can drop, each path needs at least $n$ independent answers. Thus the raw tree needs at least $2^n$ leaves. This bound survives arbitrary affine relabelings. It concerns explicit branching to reduce degree. It gives no lower bound on symbolic merging before expansion, other transformations or decision algorithms generally.

## 2. Replace branching by an identity

For Boolean $A,B$ the four possible input pairs give

$$
2Z(AB+R)=Z(R)+Z(R+A)+Z(R+B)-Z(R+A+B).
$$

For quadratic $R$ these are four ordinary quadratic sums, evaluated by binary elimination. The issue is to **discover** a representation cheaply even if the compiler receives only the expanded coefficients.

For cubic $R$, apply the [cubic cancellation bound](cancellation_budget.md) to each summand with squared threshold $1/64$. It either proves absolute normalized bias below $1/8$ or produces a list for exact summation. At this fixed threshold the number of reductions and parities is bounded by constants and the search is polynomial. Use zero with radius $1/8$ in the first case. The four coefficients have absolute sum two after dividing by two, so the combined bias radius is at most $1/4$. No individual summand needs a promise.

## 3. Recover hidden quadratic factors

Use the exterior algebra of linear forms over $\mathbb F_2$ for the top-degree coefficients. Repeated variables lower Boolean degree and disappear at top degree. Products of distinct variables use the usual alternating change of coordinates, with signs immaterial over this field. Write $T=P_4$ for the quartic part. If $a=A_2,b=B_2$, then $T=a\wedge b$. Every positive-degree homogeneous form has exterior square zero, by cancellation of cross terms. Compute by binary elimination

$$
K_j=\{C\in\Lambda^j:C\wedge T=0\},\qquad j=1,2.
$$

First suppose $T\ne0$ and $K_1=0$. Both factors must lie in $K_2$ and be independent.

**Dimension lemma.** Under these hypotheses $\dim K_2\le276$, independently of $m$.

Pick a set $I$ of four positions with coefficient one in $T$. In the equations $L\wedge T=0$, the row on $I\cup\{i\}$ for each outside position $i$ determines $L_i$ from the four entries on $I$. After substitution the remaining system on those four unknowns has rank four since $K_1=0$. Select four independent substituted rows. Let $U$ be $I$ together with the positions in their four original five-position rows. Then $|U|\le24$. Restricting $T$ to $U$ preserves all the chosen equations and the eliminations they require. Thus $T_U$ still has zero linear kernel.

Restriction from $K_2$ to pairs inside $U$ is injective. If $C$ restricts to zero, the coefficients of $C\wedge T$ with one outside position say that each cross column wedges to zero with $T_U$. Each column is therefore zero. With two outside positions each remaining pair coefficient multiplies $T_U$ and must vanish too. Hence $\dim K_2\le\binom{24}{2}=276$. The same reasoning allows the code to omit positions absent from $T$, since in that case the cross and outside coefficients vanish for any kernel element.

**Search and verification.** Enumerate the two-dimensional subspaces of this kernel. One basis per plane suffices. Changing the basis of the full factors by an invertible binary two-by-two matrix changes their Boolean product only by terms of degree at most two, since $A^2=A$ and $B^2=B$.

For each basis $a,b$ check the quartic part of the actual Boolean product. For an exact lift solve the linear system in linear forms $L,M$

$$
[P+ab]_3=[Lb+Ma]_3.
$$

The product $ab$ here includes cubic terms from overlapping variables. Constant corrections can be absorbed into $R$. Verify $R=P+(a+L)(b+M)$ has degree at most two before applying the exact identity. For the interval version any verified quartic match already leaves a cubic remainder.

Each wedge equation has at most six positions. Streaming rows from each quartic term and up to two more positions takes $O(m^6)$ row visits, each with polynomial bit cost. When at most two candidate dimensions survive, the pair search may stop eliminating early. The surviving space contains the true kernel, and every proposed identity is checked. The crude bound of $2^{552}$ ordered candidate pairs is independent of input size but far too large for routine use. Rejections, linear solves and coefficient products all cost polynomial work per candidate.

For the example of section 1, $K_1=0$ and $K_2=\langle a,b\rangle$. Indeed, wedging a linear form with a sum of at least two independent coordinate pairs is injective, as each nonzero coordinate can be tested against another pair. Separate the two halves by their degrees. The mixed component of a kernel pair is killed by the tensor product of those two injective maps and must be zero. Each pure component must wedge to zero with its own half's quadratic, hence is a multiple of that quadratic by the paired-basis argument below. There is just one candidate plane.

## 4. Degenerate cases

If $T=0$ start with a cubic. If $K_1$ contains a nonzero $L$, use it as the first coordinate. Every quartic term must contain that coordinate since $L\wedge T=0$. Both slices are cubic or lower. The code also takes a shortcut when the span of contractions of $T$ against triples of directions has dimension at most eight and the pair kernel is large. The common kernel of these linear forms is the radical of $T$, so $T$ uses only that many coordinates in an adapted basis. Fix all but three of them, at most five parities, to reach cubics.

On these slices the interval claim follows from the cubic bound alone. For the exact claim, any surviving decomposition $P=AB+R$ with quadratic remainder has $a\wedge b=0$ on the slice. At most three further parities suffice.

* If the polar rank of $a$ is at most four, pairing off coordinates gives $A=L_1L_2+L_3L_4+L+c$, possibly with fewer pairs. Fix $L_1,L_3,L$ to zero to make $A$ constant. Use an independent basis for these restrictions. The cubic coefficients on all translates are identical, so every assignment leaves degree at most two.
* If the rank is at least six, take paired coordinates $a=\sum_i e_i f_i$ with at least three pairs. Any nonpair coefficient of $b$ is zero by inspecting the quartet made from its two positions and a disjoint complete pair. Two complete pairs force their coefficients in $b$ to agree. Thus $b=\alpha a$ and $B=\alpha A+L+c$. Fixing $L$ suffices by $A^2=A$.

The [complete cubic parity search](parity_sets.md) at depth three finds such cuts without knowing $A,B$. This costs at most eight quadratic sums per cubic in the exact class, at most 256 including the small-support shortcut. This completes both guarantees.

## 5. Reproduce and interpret the tests

Run `python product_compiler_checks.py` with assertions enabled. To run one instance from this directory use

```python
from product_compiler_checks import circuit
from product_compiler import solve

answer = solve(*circuit(32), fallback=False)
print(answer["label"], answer["probability"])
print(answer["stats"])
```

The pass is opt-in through this entry point or `rewrite_budget.solve(..., product_terminal=True)`. It applies only when no checks remain. With positive $d$ it accepts only exact results, since multiplying by $2^d$ can amplify the uncertainty. At $d\le0$ the sign radius is at most $1/4$. The [previous averaging proof](rewrite_budget.md) applies to all closed branches. Only the root may use the promise. The polynomial work per attempted terminal fits the earlier node bound.

For the uncapped mathematical algorithm use `count(live, poly, row_cap=None, pair_cap=None, probes=None)` or `evaluate` with the same arguments and `approximate=True`. Inputs use integer masks as in [the parity search](parity_sets.md). Both outputs are in raw signed-count units. Defaults limit wedge rows to 250,000, candidate planes to 8,192 and probes per cubic search to 10,000, with an additional sum limit for the cancellation plan. A resource stop can leave a task open.

The [run](product_compiler_checks.log) checked 180 random products and their linear mixtures, 72 cubic remainders, 72 arbitrary phases and 1,650 earlier simulations. At $n=32$ the 5,248-gate instance required 15,808 wedge row visits and four quadratic sums for the exact answer. The $2^{32}$ lower bound counts raw parity leaves. These counts measure different operations.

**Remaining obstruction.** Add a single independent product of four fresh fair bits to the output. The sign is multiplied by $7/8$, so both choices of complement remain promised. The slice argument from section 1 still applies. The enlarged top form $T+T'$ now has zero linear and quadratic kernels. Separate old and fresh coordinates. For linear forms, wedging with the opposite top forces each part to vanish. For pairs, the bidegrees $(2,4)$ and $(4,2)$ force both pure parts to vanish. The mixed part vanishes by injectivity in bidegree $(5,1)$ since $K_1(T)=0$. A single product plus cubic is therefore impossible. Both labels remain unresolved by the implemented pass at $n=20$.

Independent components could be handled by multiplying their biases. The unresolved general issue is finding a polynomial-cost decomposition or decisive bound when many products overlap. Neither the obstruction nor the replacement theorem settles P versus BQP.
