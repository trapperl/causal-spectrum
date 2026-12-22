# Why pairwise projection can require superpolynomial work in every order

[Internal audit and direct proof for any fixed number of premises](factored_audit.md) · [Additional checks](factored_audit_checks.py)

[Algorithm and cost](factored_projection.md) · [Earlier character argument](combined_algebra.md#3-degree-on-the-renamed-variables) · [Local checks](factored_projection_checks.py)

**Research draft for independent review.** The argument below applies Kamil Braun's [generic criterion, Theorem 9.1 of arXiv:2609.23015v2, pp. 31–32](https://arxiv.org/pdf/2609.23015v2#page=31) to a ternary flow contradiction encoded by binary affine clauses. The new application has not been formally verified. The external paper's formalization does not certify the steps below. This argument needs the generic criterion, not a transfer of a pigeonhole lower bound through an arbitrary SAT reduction.

**Claim.** For all sufficiently large $m$ there are impossible positive Boolean exact-one instances with $O(m^3)$ occurrences on which every refutation using affine clauses over $\mathbb F_2$ and sound inferences from at most two earlier clauses takes $\exp(\Omega(m))$ lines. Reuse is unrestricted. An affine clause is an OR of affine equations. Fresh nonlinear definitions are excluded. Section 6 connects the claim to the [factored procedure](factored_projection.md).

The crucial step beyond a degree lower bound is to exhibit **many independent low-degree polynomials** that survive all bounded-degree polynomial calculus consequences. We do this by assigning a character to each local degree of freedom and taking products at well-separated sites. Keeping redundant coordinates would spoil the dimension comparison.

## 1. The external implication used

Use ordinary polynomial calculus over $\mathbb F_2$, with Boolean equations, linear combinations and multiplication by a variable. Let $C_B$ be the subspace of polynomials derivable with every line of ordinary degree at most $B$. A clause with affine true-indicators $g_i$ supplies the axiom $\prod_i(1-g_i)=0$.

Specialize Braun's Theorem 9.1 by taking the initial clauses themselves as the covering family. There are $v$ Boolean variables and $M$ initial clauses of width at most $w$. Take positive integers $h,k$ with $h(k+1)+1\le v$, and set

$$
D=\max(2h+w,4h+1),\qquad B=k(D+1).
$$

If $U$ is a binary linear space of polynomials of degree at most $k$ with $U\cap C_B=0$, then any refutation with $S$ lines satisfies

$$
\dim U\le (3S+M)\binom{v-h(k+1)-1+k}{k}.
$$

The reference includes the rule convention allowing any sound inference from at most two clauses. Its other convention uses complementary-parity resolution and semantic weakening. All clauses and derivations below use the binary field. The ternary field supplies the underlying combinatorics.

## 2. A coordinate system without redundant local flags

Take the nearest-neighbor graph of the three-dimensional torus $(\mathbb Z/m)^3$, orienting edges in positive coordinate directions. There are $m^3$ vertices and $3m^3$ edges. Write $D_0$ for outgoing minus incoming incidence over $\mathbb F_3$. With edge values $y$, require

$$
D_0 y=b,
$$

where $b$ is one at the origin and zero elsewhere. Summing over all vertices proves impossibility. At a vertex $u$, a star is its six incident edge values. There are $3^5=243$ legal star assignments satisfying the local equation.

Work temporarily over $\mathbb F_4$ with a primitive cube root $\omega$. For a ternary edge label $f$, write $\chi_f(y)=\omega^{f\cdot y}$. The characters on any free set of ternary coordinates are a basis, by orthogonality since three is invertible in characteristic two. On a legal star the labels are taken modulo the span of the local incidence row $d_u=D_0^\top e_u$. Indeed adding $d_u$ multiplies a character by $\omega^{b_u}$ there. Choosing one representative for each coset gives a basis by parameterizing the legal star with five free coordinates.

Of the 243 classes, one is constant and 12 are the two nonzero multiples of each of six single-edge classes. The latter are distinct because $d_u$ has six nonzero slots. Use actual single-edge representatives there. For the other 230 classes choose representatives in opposite pairs $f,-f$. For every opposite pair introduce two Boolean coordinates with interpretation on **all** edge values

$$
\operatorname{Tr}(\chi_f),\qquad \operatorname{Tr}(\omega\chi_f),
\qquad \operatorname{Tr}(z)=z+z^2.
$$

For each single-edge pair use the same two coordinates at both endpoints, in the globally fixed orientation. The two traces are invertible linear combinations over $\mathbb F_4$ of $\chi_f,\chi_{-f}$, with determinant $\omega^2+\omega=1$. Thus on each legal star the constant and 242 coordinate functions form a basis, including over $\mathbb F_2$ for binary-valued functions. There are exactly

$$
v=2(3m^3)+230m^3=236m^3
$$

global Boolean variables. They are formal variables in the refutation. Their evaluation as edge functions is used only in the proof.

**Affine flags.** For each legal star word $\sigma$ let $L_{u,\sigma}$ be the unique affine form on its 242 bits agreeing with the indicator of that word on the legal star. All coefficients can be obtained by solving constant-size binary systems. The sum of the flags is identically one as an affine form, since it agrees with one on the legal star and the basis is independent. The sum of the flags for a specified value on a specified incident edge is identically the affine indicator in that edge's two shared bits. This follows by the same basis argument on the three possible edge values and on the star.

Consequently pairwise exclusions $L_{u,\sigma}L_{u,\tau}=0$ for distinct words are already impossible. Each site would choose exactly one legal word, with agreement on every edge. These exclusions are width-two affine clauses. More generally the proof below works for any $O(m^3)$ starting clauses of bounded width whose failure polynomials, evaluated on the edge functions above, each depend on a single star and vanish whenever that star is legal. We will use that version in section 6.

## 3. A map killing all low-degree consequences

Take $B\le m^2/36$ and the polynomial system of section 1. A polynomial of degree at most $B$ evaluates to a sum of characters each supported on edges touching at most $B$ vertices, called a cover for that label. This follows by multiplying the trace expressions. A shared edge needs just one endpoint. Different terms can have different covers.

**Majority component.** After deleting fewer than $m^2/6$ vertices the remaining graph has a component larger than half the original graph. Choose independent uniform endpoints and route between them by changing the three coordinates successively. In each segment the two unchanged coordinates are independent uniform values. If $a$ vertices are deleted, a union bound gives probability at most $3a/m^2$ that one of the three entire coordinate lines meets the deletion set. The probability of endpoints in the same surviving component is therefore above one half. This probability is the sum of squared component fractions, which is at most the largest fraction. The majority component is unique and shrinks under further deletions within the bound.

Group short labels modulo gradients $D_0^\top p$. If $f-g=D_0^\top p$, then $p$ is constant on the majority component after deleting the union of their covers. Subtract that constant. The resulting potential is unique because the torus is connected. Changing covers leaves the normalization unchanged since two majority components intersect. For three short labels the union of their covers has size at most $3B<m^2/6$. Its majority component is contained in each pair's majority component. Normalized potentials therefore add along triples.

Define an $\mathbb F_4$-linear map $R$ on these characters with one independent output basis vector per represented gradient coset. Choose one short representative as its basis vector and use the ratios

$$
R(\chi_f)=\omega^{p\cdot b}R(\chi_g)
\quad\text{if }f-g=D_0^\top p
$$

with the normalization just specified. This is well-defined and never zero on a single character. Write $P$ for evaluation on edge functions followed by $R$.

**Axioms.** Boolean equations vanish on evaluation. Each clause failure polynomial evaluates to a star function $H$ zero on legal stars. Pointwise write $H=J(\chi_{d_u}-\omega^{b_u})$, dividing on illegal stars and putting $J=0$ on legal ones. Expand $J$ on that star. For each term, shifting by $d_u$ has normalized potential $e_u$ using the cover $\{u\}$. Thus the two contributions cancel under $R$.

**Rules.** Linear combinations preserve zero. For multiplication of a nonzero line by a variable, the earlier polynomial has ordinary degree at most $B-1$. Its characters have covers of size at most $B-1$. For each character of the multiplying variable translate all earlier labels by that same label. This permutes cosets and preserves ratios inside each coset, because differences are unchanged and the new covers can be taken to be the old covers enlarged by one owner vertex. The majority component after enlargement lies in the previous one. So every cancellation persists. Sum over the multiplying characters. A zero polynomial causes no issue. This proves $P(C_B)=0$ even if degrees decreased earlier by cancellation.

## 4. Counting independent images

Give the two nonconstant edge characters to the positive-edge tail. Give each other local character to its own vertex. This gives 236 labels per center, one for each of the $v$ coordinates in the dimension count. Each selected character is an $\mathbb F_4$-linear combination of two binary coordinate variables by the trace inversion above, on all edge values.

Select $k$ labels with centers pairwise at graph distance at least five. Products of their characters give a single character, with label the sum. We show that **distinct unordered selections have distinct gradient cosets**.

Use signed circulations around the unit coordinate squares. Every gradient has zero circulation. A star label affects only squares containing its center. At that vertex write each edge coefficient with the sign for travel outward. A square using two different axes sees the difference of the corresponding signed coefficients, up to the choice of traversal. The graph on six directions joining different axes is connected. Thus all circulations vanish precisely for a multiple of the incidence row. A nonconstant class affects at least two squares, since every direction pair across axes lies in a triangle of this graph and one unequal pair forces another. Further, if all affected squares contain a specified incident edge, the other five signed coefficients must be equal because deleting one direction leaves a connected graph. Subtraction of an incidence multiple then leaves a single-edge class.

Suppose two selections have the same circulations. Within each selection the affected squares from different centers are disjoint. Each center on one side must match some center on the other sharing an affected square, at distance at most two. There is at most one such center by separation and the triangle inequality. The matching is bijective and the matched contributions agree on every square. For sufficiently large $m$, diagonal vertices of a unit square share only that square, and vertices two steps apart along one axis share none. Distinct matched centers must therefore be adjacent. All their common squares contain their shared edge. By the previous paragraph both tags would have to be classes on that edge, which are assigned to just one endpoint. Hence centers coincide. Equality of circulations there gives the same class, for which we kept only one representative. This proves the assertion.

Put $L=236\cdot9^3$. Each choice rules out at most $L$ labels at distance at most four, counting itself. The number of unordered choices is at least

$$
Q=\frac{1}{k!}\prod_{i=0}^{k-1}(v-Li)
$$

when the factors are positive. The corresponding degree-$k$ products have independent images under $P$ over $\mathbb F_4$. To return to the binary field, take the matrix of $P$ on ordinary monomials through degree $k$. Its rank over $\mathbb F_4$ is at least $Q$, since these products are combinations of its columns. Choose that many independent **monomial columns**. Their binary span in the polynomial domain is a space $U$ of dimension at least $Q$ disjoint from $C_B$, by section 3. No assumption that the trace coordinates themselves are individual characters is needed.

## 5. Size estimate

Take fixed $w=2$, $h=2L+4$, $D$ as in section 1 and $k=\lfloor m^2/(36(D+1))\rfloor$. For sufficiently large $m$, $k\ge1$, $h(k+1)+1\le v$, $Lk<v$ and $B=k(D+1)\le m^2/36$. The constants are large but independent of $m$. Comparing the products in section 1 and section 4 gives

$$
3S+M\ \ge\
\frac{Q}{\binom{v-h(k+1)-1+k}{k}}
\ \ge\
\left(\frac{v-Lk}{v-(h-1)k}\right)^k
\ \ge\
\left(1+\frac{(h-1-L)k}{v}\right)^k.
$$

The logarithm of the last expression is $\Omega(k^2/v)=\Omega(m)$ since $k/v$ tends to zero. As $M=O(m^3)$, the claim follows.

## 6. Transfer to the actual exact-one input

An arbitrary reduction to triples would not justify a proof-size transfer. Here the auxiliary bits admit an **affine substitution on every proof line**.

At each vertex use a list of bits for its legal star words. Require exactly one by a binary tree of disjoint sums with root fixed to one. For each incident edge and symbol, require the sum of the corresponding flags to equal a shared bit for that edge and symbol. These sublists have fixed positive size. Use $E(F,F,T)$ for constants, $E(a,\bar a,F)$ for complements, and $E(a,b,\bar c)$ for a disjoint sum $c=a+b$ in ordinary integers. Internal wires are private. These are $O(m^3)$ positive triples and they are impossible by the flow argument.

Substitute $0,1$ for constants, the affine flags for word bits, the shared two-bit affine indicators for edge-symbol bits, the XOR of descendant flags for each private sum, and one plus the form for complements. Section 2 ensures these assignments agree as affine forms at every shared root. The odd-parity clauses become identities. Each product check is on a single star and holds on any legal value of that star, including for shared edge bits. Thus the substituted clauses have width at most two and meet the local hypothesis of section 2. Tautological initial clauses can be retained.

Substitution preserves every sound one- or two-parent inference because composition sends each assignment of the new variables to an assignment of the old ones. The final false clause remains false. The resulting proof in the $v$ coordinates has at most the original line count. Sections 1–5 therefore apply to the starting triple representation used by the projection procedure, even with unrestricted reuse. Every pair join creates one such consequence. Factoring the product this way cannot keep all work polynomial.

**Review priorities.** Check the hypotheses and version of Braun's theorem, the normalization under variable multiplication, the distinct-coset argument and the affine substitution of the shared roots. The [finite tests](factored_projection_checks.py) find rank 243 at each of the three charges, invert the tables, check disjoint sums and all 54 shared edge-symbol roots, and verify the local circulation assertions on all 242 nonconstant classes. They do not certify the global proof. The theorem here concerns only the stated clause system. The original ternary summation itself supplies a short contradiction when the network description is known.
