# How many quadratic functions does a network need?

[Previous product compiler](product_compiler.md) · [New pass](network_compiler.py) · [Checks](network_compiler_checks.py) · [Run log](network_compiler_checks.log)

Next · [Cancellation or a short list of controls](quartic_controls.md)

**Result.** For the quadratic network on disjoint input pairs defined below, the minimum number of quadratic functions needed by a quadratic combiner is exactly a binary matrix rank. The minimum holds even against alternative quadratic functions on all the input bits. A factored program can be compressed without listing its quartic interactions.

There is also a link to the decision problem. At unit scale with no checks, a promised network in this class has rank **at most 18**. A larger rank certifies GAP. The bound is sufficient and may be loose. Outside this class even promised, easily decided programs can require an unbounded number of functions in the same model.

## 1. Specify the representation being minimized

On Boolean inputs $w$ with arithmetic over $\mathbb F_2$, minimize $s$ in the pointwise identity

$$
P(w)=R(w)+q(F_1(w),\ldots,F_s(w)),
\qquad \deg R,\deg q,\deg F_i\le2.
$$

The remainder is free because the compiler already sums a quadratic in polynomial time. Every proposed representation must agree on every input. Equal output probabilities alone would allow replacing a function by another with the same count, which is a different problem. With unrestricted functions one could simply take $F_1=P$.

Define $k$ as the minimum number of products $A_iB_i$ of quadratics or lower needed in addition to a quadratic remainder. Then $s=2k$. To see this, every $k$-product formula uses at most $2k$ functions. Conversely, the polar matrix of a quadratic on $s$ bits is alternating. Pairing off nonzero entries by simultaneous row and column elimination writes it as at most $\lfloor s/2\rfloor$ products of linear forms plus affine terms. Substitute the $F_i$ and absorb those affine terms into $R$. At a minimum no feature can be an affine combination of the others. Independence here is algebraic linear independence modulo constants, with no assumption about statistical independence.

## 2. The class and a constructive upper bound

Take $t$ disjoint bit pairs, set $z_i=x_i y_i$, and allow

$$
P=R(w)+\sum_{i<j} C_{ij}z_i z_j.
$$

Here $R$ may couple any bits, including extra ones. The matrix $C$ is symmetric with zero diagonal, with binary rank $r$. Products of XORs of the $z_i$ may overlap arbitrarily and reuse the same $z_i$ many times. Products $z_i^2=z_i$ go into $R$.

A nonzero column $u=Ce_i$ has some $u_j=1$. Read $v=Ce_j$. Replace $C$ by $C+uv^T+vu^T$ and save $(u^Tz)(v^Tz)$. The update clears rows and columns $i,j$. In pivot coordinates this is elimination of a nonsingular alternating two-by-two block, reducing rank by exactly two. Account for the linear terms $u_\ell v_\ell z_\ell$ of the product across all indices by XORing the componentwise intersection of its masks into the diagonal correction. After $r/2$ pivots the rest is quadratic in $w$. Thus $s\le r$.

**Implicit input.** For a list of products $(a^Tz)(b^Tz)$, each requested column $i$ is the XOR of $a_i b+b_i a$ over the input and saved products. A zero column stays zero at every later pivot. The code reads one column per used pair, including pivot partners. With $L$ products this takes $O(t(L+t))$ vector operations on $t$-bit masks plus decoding and input processing. In particular it avoids distributing all products over pairs of terms. High rank can still require quadratic storage in $t$.

**Explicit input.** For an already expanded phase with no cubic terms, group variables by the list of quartic monomials in which they occur. Every used group must have even size since partners always occur together. Conversely, pair within each even group in any order. Every quartic then consists of exactly two entire pairs. This proves recognition is complete in the given coordinates. Arbitrary invertible affine changes preserve the mathematical minimum by substitution in both directions. Recovering a hidden pairing after such a change is outside this recognizer's guarantee.

## 3. Why no smaller set of quadratic functions works

Let $T$ be the degree-four part of the Boolean phase. Treat top-degree forms as exterior forms. A repeated variable lowers degree, so multiplication at top degree is exterior multiplication. Signs disappear in characteristic two.

For any set $S$ of $4j$ input positions define $D_j(T)_S$ as the parity of partitions of $S$ into $j$ unordered quartets, all with coefficient one in $T$. Use $D_0=1$. These coefficients are for the **proof**. The compiler never enumerates the partitions.

Two elementary facts give a lower bound.

1. For $T=U+V$, $D_j(T)=\sum_{h=0}^j D_h(U)\wedge D_{j-h}(V)$. Expand each coefficient product by assigning its quartets to $U$ or $V$. Exterior multiplication enforces disjointness.
2. If $T=a\wedge b$ for two quadratic parts, $D_j(T)=0$ for $j\ge2$. Expand the quartets into one pair from $a$ and one from $b$. For each fixed collection of disjoint pairs labeled by source, there are $j!$ ways to match the $a$ pairs to the $b$ pairs. They have identical coefficient product and cancel in pairs.

It follows that $D_j$ vanishes above the number of products in **any** quadratic product formula. Overlaps and all lower terms are allowed.

An alternating matrix of rank $r$ has a nonsingular principal submatrix of order $r$. This follows by the same two-index elimination, recursively selecting a nonsingular principal block of the Schur complement and adjoining the two pivots. Take $S$ to be both input bits for each selected index. Partitions contributing to $D_{r/2}(T)_S$ are precisely perfect matchings of the selected graph. Their parity is its determinant over $\mathbb F_2$. In the determinant expansion fixed points vanish, and reversing the first cycle of length at least three, ordered by smallest vertex, pairs off all permutations except products of transpositions. The determinant is one. Thus $k\ge r/2$, proving

$$
\boxed{s=r,\qquad k=r/2}.
$$

For $r=0$ the remainder alone suffices. This lower bound is stronger than minimizing among combinations of the given $z_i$.

## 4. Why large rank precludes a promised winner here

Write $b(P)=\mathbb E_w(-1)^{P(w)}$ with uniform independent input bits. Fix $y$ and all extra bits. The phase in $x$ is quadratic with polar matrix

$$
M(y)=H+\operatorname{diag}(y) C\operatorname{diag}(y),
$$

where $H$ comes from $R$. The absolute quadratic bias is at most $2^{-\operatorname{rank} M/2}$, by squaring and averaging over differences. Only directions in the polar kernel can contribute. Averaging the bound over $y$ is valid irrespective of the lower terms.

**Matrix lemma.** More generally let the upper entries of an alternating matrix be

$$
M_{ij}=h_{ij}+a_{ij}y_i+b_{ij}y_j+C_{ij}y_i y_j.
$$

With independent uniform $y_i$ and $\operatorname{rank} C\ge2k$,

$$
\mathbb E_y 2^{-\operatorname{rank}M(y)/2}\le B_k,
\quad B_{-1}=B_0=1,\quad B_k=\tfrac34B_{k-1}+\tfrac18B_{k-2}.
$$

**Proof.** The sequence decreases by induction. The base case $k=0$ is immediate. We may restrict to a nonsingular principal submatrix of $C$ of order $2k$ by stopping the principal-block construction at $k$ pivot pairs. Restricting $M$ can only decrease its rank.

The matching parity of this block is odd. Group matchings by the partner $j$ of a fixed vertex $i$. For some $j$, $C_{ij}=1$ and deleting $i,j$ leaves nonsingular $C_0$ of order $2k-2$. Expose just $y_i,y_j$. The entry $M_{ij}$ contains the product $y_i y_j$, so it is one with probability $p\ge1/4$. The other bits remain uniform.

* If the entry is zero, delete the two positions, bounding the conditional expectation above by $B_{k-1}$.
* If it is one, eliminate the two positions by a Schur complement. The rank drops by exactly two, supplying a factor $1/2$. Each remaining row's two pivot entries are affine functions of that row's own bit. Hence the new entries still have the displayed form. Their leading coefficient matrix is $C_0+uv^T+vu^T$, where $u,v$ are the two columns of slopes. Its rank is at least $2k-4$. This branch costs at most $B_{k-2}/2$, using the trivial bound for $k=1$.

Since $B_{k-1}\ge B_{k-2}/2$, the worst mixture occurs at $p=1/4$. This proves the recurrence. Keeping the affine terms in the matrix lemma is essential since elimination can create them.

**Decision.** We have $|b(P)|\le B_{r/2}$. At unit scale with no checks the sign is $1-2p_{\rm out}=b(P)$. The promise requires magnitude at least $1/3$, whereas

$$
B_9=181657/524288>1/3,\qquad B_{10}=646981/2097152<1/3.
$$

Thus rank at least 20 certifies GAP. Otherwise rank is at most 18, and the [four-sum identity](product_compiler.md) iterated on the compressed products takes $4^{r/2}=2^r\le262144$ quadratic sums. The worst-case constant is substantial, but discovery and evaluation together take polynomial time on this class. The count is an upper bound for this method.

For sign $2^d b(P)$ the code multiplies the bound by $2^d$ **before** checking GAP. The same guarantee holds for $d\le0$. Positive $d$ can defeat the fixed cutoff. An unresolved check system cannot simply be discarded.

## 5. Why globally minimizing features cannot finish the proof alone

Take one shared bit $g$ and independent triples of fresh bits. Set

$$
P=g\sum_{i=1}^n a_i b_i c_i .
$$

It is a polynomial-size gate family. Prepare the inputs with H, then for each term compute $g a_i$ and $b_i c_i$ into clean scratch, toggle the output by their product and uncompute. Conditioning on $g$ gives sign $(1+(3/4)^n)/2$. Thus $p_{\rm out}<1/4$, with the opposite winner available by complementing the output.

Nevertheless **any** quadratic combiner needs $s\ge n/2$ features. Take the difference in direction $g$. For a product of quadratics its cubic part is a sum of at most two linear-times-quadratic terms, by the product difference identity. With $s/2$ products, setting at most $s$ linear forms to zero therefore kills the cubic part. Restrict to the triple coordinates. The [disjoint triples argument](product_compiler.md) shows this takes codimension at least $n/2$. Indeed a codimension-$h$ solution contains a direction active on at least $n-h$ triples, with contraction rank at least $2(n-h)$ but at most $2h$. This proves the claim.

All quartets here share $g$, so the partition bound alone gives only one product. One conditional split still gives the winner immediately. In particular the promise does **not** impose a universal logarithmic bound on the exact global feature count. A compiler can benefit from discovering conditional simplifications before globally minimizing the representation.

## 6. Reproduce the checks

Run `python network_compiler_checks.py` from this directory with assertions enabled.

```python
from product_compiler_checks import circuit
from network_compiler import solve

answer = solve(*circuit(20, extra=True))
print(answer["rank"], answer["products"], answer["sums"], answer["label"])
# 4 2 16 NO
```

The standalone pass first tries the declared quadratic aliases directly. If that fails it tries the earlier bounded-degree substitution and recognizes explicit coefficients. The latter route can materialize quartic terms. The previous compiler entry points are unchanged. The default declaration limit is 2,048 variables. Use `variables=None` to remove this practical limit. A sum cap can also cause abstention. Direct calls to `Plan.count()` do exponential work in the rank, so use `decide(plan)` for the bounded decision procedure.

The [log](network_compiler_checks.log) includes all 1,024 graphs on five pairs, random networks with quadratic remainders, independent checks of partition witnesses, random conditional matrices and the shared-guard identity. Both complements of the previous extra-quartic obstruction are now exact. A 1,025-gate factored example used 256 column queries and four quadratic sums without listing 16,384 quartics. On the earlier 1,650-circuit panel the standalone pass resolved 961 and abstained on 689. Every returned classification agreed with direct simulation.

The theorem covers one class of normalized phases. It does not show that an arbitrary promised circuit admits an affordable decomposition into that class or establish P = BQP.
