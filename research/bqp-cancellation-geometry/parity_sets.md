# Finding a minimum set of hidden parities

[Single-parity rule](joint_compiler.md) · [Search and compiler](parity_sets.py) · [Checks](parity_sets_checks.py) · [Results](parity_sets_checks.log)

Next · [Finding hidden groups and choosing how to evaluate them](block_compiler.md)

**Question.** Given the joint cubic sign calculation, can the compiler declare several parities together so that fixing their values removes every cubic term? The parities can mix data bits and check selectors. The same set must work for every assignment.

**Result.** For a Boolean polynomial of degree at most three on $n$ bits, there is a complete search through $d$ independent parities in $2^{O(d^2)}\mathrm{poly}(n)$ time. It returns a minimum set if one exists within the limit. It avoids enumerating all collections of linear functions on $n$ bits. Under a rank separation condition the search takes $2^{O(d)}\mathrm{poly}(n)$ time. Once found, $d$ parities leave $2^d$ quadratic sums.

This is a bound for a fixed collection. An adaptive calculation can choose different parities in different branches or factor a sum into independent pieces. It may cost less. Nothing here bounds the minimum $d$ for unrestricted circuits by a constant or a logarithm.

## 1. Use the search

Run from this directory with standard Python.

```python
from parity_sets import solve
from parity_sets_checks import mixed

gates, out = mixed(6, 1)
answer = solve(gates, out, depth=7)
report = answer['search']
print(answer['label'], report.status, len(report.forms), report.cases)
# NO minimum 7 128
```

For a polynomial use `find_parities(poly, depth, probes=None)` for the complete mathematical search with no probe cap. The code also handles a Python recursion limit by returning `unknown`. Monomials are integer masks, with bit $i$ representing variable $i$ and the zero mask representing the constant one. Use a set of monomials with coefficient one. Each returned mask represents an XOR of the selected bits in the [joint phase](joint_compiler.md), which may include auxiliary and selector variables.

The status `minimum` certifies the smallest dimension, `absent` rules out all sets through the tested depth, and `unknown` reports a resource stop. A probe is one recursive visit or one direction rank test. Different probes need different amounts of work. The combined entry point defaults to depth four, 50,000 probes and 256 quadratic sums. It limits depth to the base-two logarithm of the evaluation budget, rounded down. It preserves the previous solver as a fallback. The search report is absent if the earlier declaration failed or the checks were already inconsistent.

## 2. The space the compiler is looking for

Work over $\mathbb F_2$. Let $P$ be the polynomial in the signed sum and let $T(u,v,w)=D_uD_vD_w P(0)$, where $D_uP(x)=P(x+u)+P(x)$. A cubic monomial contributes the six assignments of its three distinct coordinates to the three directions. Thus $T$ is trilinear, symmetric, and zero when two directions coincide. Terms of degree below three contribute zero.

A set of $d$ independent linear parities defines a common kernel $W$ of codimension $d$. All assignments give affine translates of $W$. The cubic coefficients after restriction are the evaluations of $T$ on triples of basis directions of $W$. Translation does not change these coefficients. Therefore

$$
\text{all assignments leave degree at most two}
\quad\Longleftrightarrow\quad T(W,W,W)=0.
$$

The compiler checks proposed forms by eliminating one pivot per parity at value zero and testing for surviving triples. Evaluation uses the same eliminations for both values and keeps the lower-degree terms. The slices partition the original assignments, so their signed counts add with the original normalization. This gives a minimum for the chosen joint polynomial before adaptive rewrites.

## 3. A fast rank test

For each direction $v$, form the alternating bilinear matrix $B_v$ defined by $B_v(x,y)=T(v,x,y)$. It is a binary sum of the coordinate matrices indicated by $v$. These matrices come directly from the list of cubic terms.

If $v\in W$ and $W$ solves the problem with codimension at most $d$, then

$$
\operatorname{rank} B_v\le 2d.
$$

In a basis starting with $W$ the upper left block is zero. The remaining rows and columns contribute at most $d$ each. Consequently a space $H$ of dimension $d+1$ in which **every nonzero direction** has rank above $2d$ rules out such a $W$. Otherwise $W$ and $H$ would have a nonzero intersection.

The compiler scans coordinate directions. Starting with $H=0$, try every $u\in H$ until $e_i+u$ has rank at most $2d$. Save this adjusted direction. If none passes, add $e_i$ to the basis of $H$. This maintains the high-rank property for every nonzero combination. Coordinates absent from all triples can simply be included among the saved directions.

At the end, the saved directions form a complement to $H$. Each saved $e_i+u$ uses only its own nonpivot coordinate and earlier high-rank pivots. The code reads off the equations for that complement and verifies all cubic coefficients. If verification succeeds, its codimension $\dim H$ is minimal at this bound, since any smaller solution must intersect $H$. If verification fails, the compiler also tries a seeded collection of dense directions to certify exclusion. It checks every nonzero combination in each proposed high-rank space. Unsuccessful trials never certify absence.

**When this suffices.** Suppose the minimum has codimension $s$ and every direction outside a solution $W$ has rank greater than $2s$. At bound $s$, the low-rank directions are exactly $W$. At each smaller bound all saved directions still lie in $W$, so the scan must exceed the smaller limit. At $s$ the scan recovers $W$ directly. Testing at most $2^s$ combinations per coordinate per bound costs $2^{O(s)}\mathrm{poly}(n)$ including verification. Without this separation, individually low-rank directions need not span a solution.

## 4. Complete search when the fast test is inconclusive

Search bounds in increasing order. Zero parities require no triples. At one parity use the [seven-candidate test](joint_compiler.md). For larger bounds, use the following procedure if the rank test has not already settled the question.

**Find a small set of directions.** By binary elimination select $d+1$ coordinate directions whose matrices $B_v$ are linearly independent. If the whole map $v\mapsto B_v$ has rank at most $d$, its kernel already works. A basis for its equations comes from the linear forms $v\mapsto T(v,e_i,e_j)$.

Otherwise let $U$ be the span of the chosen directions. If a solution $W$ exists, there must be some nonzero $v\in U\cap W$. Independence guarantees $B_v\ne0$. Try the $2^{d+1}-1$ nonzero directions of $U$. Discard any above rank $2d$.

**Find one necessary branch.** For a surviving $v$ of rank $2r$, select any $r+1$ independent rows of $B_v$. Alternating matrices have even rank because each nonzero off-diagonal pair can be split off as an invertible two-dimensional block by simultaneous row and column operations.

For the direction actually in $W$, the restrictions to $W$ of the entire row space have dimension at most $r$. To see this, quotient out the kernel of $B_v$. In the resulting nondegenerate space of dimension $2r$, the image of $W$ lies in its own orthogonal complement and so has dimension at most $r$. That image dimension is the rank of the map from $W$ into the dual space given by $B_v$, equivalently the rank of all the rows restricted to $W$.

Thus some nonzero combination of the $r+1$ selected rows vanishes on $W$. The combination is a nonzero parity on the full space because the rows were independent. Try each such parity $L$, restrict the cubic part to $L=0$, and recurse with allowance $d-1$. For the correct branch the same $W$ is still available inside $\ker L$ with codimension reduced by one. The remaining parities work on both slices by translation invariance. Conversely, every successful branch gives a valid set on the full space. This proves completeness by induction.

**Cost.** At allowance $j$ there are fewer than $2^{j+1}$ directions and fewer than $2^{j+1}$ row combinations per direction. Their product bounds the number of children. Multiplying these bounds over decreasing allowances gives at most $2^{d^2+3d}$ paths to full depth. Rank scans, unsuccessful candidates, verification and the loop over smaller starting bounds preserve the $2^{O(d^2)}\mathrm{poly}(n)$ bound. The implementation discards repeated row combinations at a node.

This guarantees polynomial discovery for $d=O(\sqrt{\log n})$ with sufficient resources. For $d=O(\log n)$, evaluation remains polynomial but the general search bound can be quasipolynomial. The separated case above has a polynomial guarantee at logarithmic $d$ too.

## 5. A growing family with a provably minimum set

The native generator `mixed(b, R)` prepares $b+1$ uniform bits $z_0,\ldots,z_b$, a uniform guard $g$ and $N=R(2^b-1)$ uniform bits $y_i$. Put $w_j=z_0\oplus z_j$ for $1\le j\le b$. Use each nonzero binary form $L_i$ of the $b$ bits $w$ exactly $R$ times. Set $Y_i=y_i\oplus y_{i+1}$ except for the last bit, which stays unchanged. The change to $Y$ is invertible.

For each occurrence the gates compute $Q_i=L_i(w)Y_i$ by expanding its pair terms directly into a scratch bit. A private masked test rejects when $gQ_i=1$. Scratch is then restored. No list of $w_j$ or $L_i$ is supplied to the compiler.

In the earlier quadratic declaration a name $a_i$ represents $Q_i$. The two paths have equal final data labels, so their duplicate definitions collapse. Up to invertible changes of equation basis the checks are $a_i\oplus Q_i=0$ and $ga_i=0$. Their selectors are denoted by $t_i,u_i$. The joint cubic part is

$$
\bigoplus_{i=1}^N \left(t_i L_i(w)Y_i\oplus u_i g a_i\right).
$$

Fixing $g$ and the $b$ bits $w_j$ suffices. For a direction outside their common kernel, either its guard is one, giving a contraction of rank at least $2N$ on the $u,a$ subspace, or its $w$ value is nonzero. In the latter case $A=R2^{b-1}$ forms evaluate to one, giving rank at least $2A$ on the $t,Y$ subspace. Whenever $A>b+1$, the fast rank condition holds. The kernel has codimension $b+1$, and any solution of smaller codimension would have to contain an outside direction of excessive rank. Hence **exactly $b+1$ parities are necessary and sufficient**. This is a logarithmic number in the growing family.

An independent check of the sign uses the guard. It disables rejection half the time. When enabled, $w=0$ passes all tests. Otherwise $A$ independent uniform bits must vanish. Before the optional output complement,

$$
s=\frac{1}{2}\left(1+\frac{1+(2^b-1)2^{-A}}{2^b}\right).
$$

This exceeds $1/2$, so the two complements give opposite promised labels. The largest recorded instance used 1,207 gates and 126 quadratic checks. Rank recovery took 737 direction tests across the attempted bounds and certified seven parities. Evaluating their 128 assignments recovered the formula. The earlier adaptive compiler used 63 quadratic sums on this input, so the fixed minimum is not a speed record.

## 6. Verification

Run `python parity_sets_checks.py` in this directory. The [log](parity_sets_checks.log) records all results.

- All 1,024 possible cubic parts on five variables and 132 additional polynomials on six to eight variables were checked. An independent search enumerated subspaces in reduced row echelon form and tested third differences of the truth tables. The minimum dimensions, rejections at smaller bounds and exact signed counts all agreed. The complete recursive route was entered 192 times during the minimum searches.
- The growing family was checked for $b=1$ through $6$ with both output labels, using the formula at all sizes and two direct simulators for $b\le2$.
- All 1,650 earlier native circuits matched exact simulation using depth four and a 100,000-probe limit. The compiler found a minimum through four parities on 1,447, and 170 already had inconsistent checks giving sign zero. On 33 the compiler proved absence through four and used the adaptive route.
- Among the 28 previously over-budget inputs, two needed three fixed parities, six needed four, and 20 needed more than four. Earlier adaptive plans still solved all 28. A separate deliberately capped test verifies that exhaustion returns `unknown`.

The remaining issue for fixed parities is the gap between the $2^{O(d^2)}$ discovery bound and the $2^d$ evaluation cost. Even a faster search would still require a separate argument to show when a small fixed set or a compact adaptive plan exists.
