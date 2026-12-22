# Why sharing expanded algebraic proofs does not rescue these branches

[Combined theorem](combined_bound.md) · [Construction and local laws](combined_construction.md) · [Earlier PCR argument](shared.md#4-lower-bound-even-when-every-algebraic-line-can-be-reused)

[The internal audit](combined_audit.md) records the shared-input correction and a direct proof of the size estimate in section 4 below.

**Algebra lemma.** Fix any positive assignment $P$ on at most $2m$ placement indicators of the constructed strip. Include its pins, the ordinary placement CNF and any collection of clauses of width at most $m$ satisfied with probability one in the local laws conditioned on $P$. Over any one field, every polynomial calculus resolution (PCR) refutation has expanded size $\exp(\Omega(m))$. Constants are independent of the field, pins and added clauses.

We use ordinary PCR on Boolean variables with formal complements. A clause sets the product of its literal-falsity indicators to zero. Include Boolean axioms and the sum-to-one equations for complementary variables. Proofs use linear combinations over the field and multiplication by a variable, ending in $1=0$. Degree is maximum ordinary polynomial degree, with no uncharged reduction modulo arbitrary relations. Size counts monomial occurrences in expanded lines, counting a line once even if reused. We use the size–degree theorem of [Impagliazzo, Pudlák and Sgall](https://doi.org/10.1007/s000370050024) in the PCR formulation of [Lagarde, Nordström, Sokolov and Swernofsky, p. 2](https://jakobnordstrom.se/docs/publications/TradeoffsSizeDegreePC_ITCS20.pdf). A width-$k$ CNF on $n$ Boolean variables with PCR refutation size $S$ has a refutation of degree at most $k+O(\sqrt{n\log S})$.

**The obstacle to a direct application.** The outer encoding has up to $O(m^7)$ variables. A degree bound of order $m^2$ there would give no useful size bound. Instead we first identify variables by their local interpretations. Simply expanding products of functions inside a large proof could destroy the very size bound we are trying to establish.

## 1. A substitution with few different functions

Pick $q\in\{2,3\}$ different from the characteristic of the proof field. Activate the inner $q$ network and give the other network all-zero edges. Work on arbitrary edge values $y$ of the active torus. Use the local evaluators of [construction section 1](combined_construction.md) for its variables, even when a vertex's demand fails.

Choose a complete outer view $V$ realizing $P$. Use the deterministic share and residual-tree assignment of [construction section 4](combined_construction.md) for this fixed view. The choice of active network here need not be the one used to produce the signed integer tables. The view exposed only a few shares of each secret and is compatible locally with either choice.

**One key per owner triple and Boolean function.** Freeze $V$, all choices of the remaining share indices, the residual trees, their roots and the off-constraint defaults once for the whole formula. For each nonconstant placement take the inner triple $j$ of its fixed outer owner. Once the three inner bits of $j$ are specified, all shares used in this clique are determined, so every edge, gate output and placement read from the owner is determined. Even on invalid bit triples the fixed procedure defines a Boolean value by leaving the final residual equation unchecked. Give repeated argument positions their first value if an artificial input to the truth table supplies inconsistent copies. Such an input never arises from actual inner data.

The key for a placement $u$ is the pair

$$
(j,g_u),\qquad g_u:\{0,1\}^3\longrightarrow\{0,1\}.
$$

Even a directly read share retains the whole owner triple in its key. Never merge variables on the strength of an equal truth table at **different** triples. The only exceptions are literal outer constants with no owner, for which two dedicated keys suffice. There are at most $256|J|+2$ keys, with $|J|$ denoting the number of inner triples. This is $O(m^3)$ uniformly in $P,V$ and the proof field. Each key's value on actual torus edge data depends only on the edges incident to the set $A_j$ of at most $a=4$ vertices defined in [construction section 1](combined_construction.md). A key may occur at several different outer stars in the cliques of $j$.

**Local validity of all input clauses.** Take an original clause before renaming, including an arbitrary learned ban. Use its own occurrences to list its at most $m$ outer owners. On any torus edge data satisfying the active demand on the union of its $A_j$, the owner triples hold. The [fixed-refinement argument](combined_construction.md#4-signed-integer-tables-for-every-positive-pin) gives a positive outer view on these owners together with $V$, using at most $m+2m=3m$ stars. A violation would contradict probability one of the clause conditional on $P$. This includes unit pins and the original input rules.

When repeated literals collapse in the renamed clause, the distinct owner **stars** of the original occurrences might no longer appear in the syntax. Their triple keys still occur. The same union of $A_j$ therefore certifies all original occurrences. The renamed clause evaluated on these functions has the same truth value as the original. Tautologies require no such argument.

## 2. Rename before measuring degree

Replace all placement variables in a group by a single formal Boolean variable and their complements by its formal complement. Do this syntactically on the CNF and the proof. Do **not** insert the edge functions as polynomials. The renamed CNF has $n=O(m^3)$ variables and width at most $m$. The renamed proof is still a derivation since renaming commutes with both PCR rules. Collecting equal terms cannot increase monomial count.

For ordinary CNF conventions delete tautological clauses and duplicate literals. Their unsimplified PCR axioms are recoverable at polynomial cost per used clause. Multiply the shortened product by any missing repeated factors. For a complementary pair derive $x\bar x=0$ from $x+\bar x=1$ multiplied by $x$ and $x^2=x$, then multiply by the remaining factors. Thus a proof of size $S$ gives one of size at most $\operatorname{poly}(m)(S+1)$ after simplification. It is enough to include the simplified images of the input clauses actually used in the proof. Each used original clause axiom is a nonzero monomial before renaming, so there are at most $S$ such uses. Each repair needs $O(m+1)$ monomial occurrences. This also handles a potentially enormous set of available bans. No functional definitions are added to the CNF. Identifying variables can restrict the assignments of a formula. The direction used here is from a short original proof to a short proof after identification.

## 3. Degree on the renamed variables

We spell out the argument to handle the learned clauses. Extend the proof field to contain a primitive $q$th root of unity $\omega$ if necessary. A refutation over the original field is also one over the extension. Because $q$ is invertible there, the characters

$$
\chi_f(y)=\omega^{f\cdot y},\qquad f\in\mathbb F_q^{E},
$$

form a basis for functions of the edges. Evaluate a renamed variable by its Boolean function, and its complement by one minus that function. A degree-$d$ polynomial evaluates to a sum of characters, each supported on edges incident to a set of at most $ad$ vertices. Each monomial can have its own such cover.

Take $d=\lfloor m^2/(36a)\rfloor$ and sufficiently large $m$ that $d\ge m$. Group the short labels modulo gradients, where a gradient is $D_q^\top p$. If $f-g=D_q^\top p$, remove the union of covers of $f,g$. The potential $p$ is constant on the remaining majority component because every internal edge has zero gradient. Normalize that constant to zero. This is well-defined by the [majority-component proof](combined_construction.md#local-laws-with-denominators-that-are-powers-of-three). Two valid majority components intersect, and all potentials differ only by a constant. For three covers their union has size at most $3ad<m^2/6$. Its majority component lies in all three pairwise majority components. Thus normalized potentials add exactly.

Give each coset its own formal basis vector. With one short representative per represented coset, define a linear map $R$ on the short characters by the ratios

$$
R(\chi_f)=\omega^{p\cdot b}R(\chi_g)
\quad\text{when } f-g=D_q^\top p
$$

with normalized $p$ and unit coefficient for each representative. Here $b$ is the single charge at the origin. In particular $R(1)\ne0$.

**Clauses.** A clause product after evaluation is a function $H$ of edges incident to a set $A$ with $|A|\le am$. It vanishes when all vertices of $A$ have correct divergence, by section 1. On this finite domain write

$$
H=\sum_{v\in A} J_v(\omega^{(D_q y)_v-b_v}-1).
$$

Choose the first violated vertex at each bad point, divide by its nonzero factor and put all other coefficients there to zero. On a good point use all zeros. Each $J_v$ is still a function only of the edges touching $A$. For every character in it, multiplying by $\omega^{(D_q y)_v}$ shifts its label by $D_q^\top e_v$. Both labels are covered by $A$, and $e_v$ is already normalized off $A$. The two terms cancel under $R$. So each clause product maps to zero. The Boolean and complementary axioms evaluate identically to zero.

**PCR rules.** Addition is linear. In a multiplication step the premiss has ordinary degree at most $d-1$ unless it is zero. Expand the multiplying variable into characters covered by its template. Fix one of those characters and shift every label of the premiss by the same label. Covers enlarge by at most $a$. Differences are unchanged, cosets are translated bijectively and the normalized potentials are unchanged because the new majority component lies in the old one when the covers are enlarged. Thus cancellation in each coset persists. Sum over the multiplying characters. Induction sends every line of a degree-$d$ proof to zero, contradicting $R(1)\ne0$.

## 4. Size, reuse and the exact-cover cache

The degree bound on the renamed CNF and the size–degree theorem imply

$$
\Omega(m^2)\le m+O\!\left(\sqrt{m^3\log(\operatorname{poly}(m)(S+1))}\right).
$$

It follows that $\log(S+1)=\Omega(m)$. More explicitly, if the degree lower bound is $\delta m^2$ and the renamed variable count is at most $C m^3$, then for sufficiently large $m$ the gap above the clause width is at least $\delta m^2/2$. Squaring and dividing by $O(m^3)$ gives a log-size lower bound of order $m$. The repair overhead subtracts only $O(\log m)$. The argument permits unrestricted reuse of expanded lines within each field. A new invocation can pick its own field because its incoming exclusions hold in the common outer support. This proves the algebra lemma. $\square$

**One further consequence.** On the unpinned impossible board, the plain exact-cover recurrence that caches by the set of uncovered requirements needs $\exp(\Omega(m))$ states. Use the [boundary-clause proof per state](shared.md#5-why-this-applies-to-the-exact-cache-in-section-1), with no off-switch literal to remove. At a state with requirements $R'$, the boundary clause lists placements covering a requirement both inside and outside $R'$. The chosen requirement gives a clause of boundary or internal candidates. For an internal placement $x$, every extra literal in the child boundary outside the parent boundary conflicts with $x$. Pair exclusions eliminate them, giving a subclause of the parent boundary disjoined with $\neg x$. Eliminate all internal choices to derive the boundary clause, empty at the root. This takes polynomial resolution work per state with shared children. Resolution has polynomial-size PCR simulation. The bound follows by section 4. It concerns the complete recurrence, with no additional forms of pruning or merging assumed.

This proof does not cover arbitrary circuit representations of polynomials, fresh extension variables, or proofs that pass unrestricted algebraic consequences between fields. [Section 4 of the combined theorem](combined_bound.md#4-a-short-proof-outside-the-rules) uses precisely such extra expressive power.
