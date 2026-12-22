# A modular obstruction for affine-supported quadratic signs

[Consequences and limitations](affine_precision.md) · [Earlier torus construction](factored_lower_bound.md) · [Binary annihilator](global_rows.md)

**Research draft.** This proof reuses the project's ternary flow encoding and its method of killing high-codimension supports. The changes are an expanding graph, an argument for independent characters using deletion instead of squares, and arithmetic modulo powers of two to handle signed quadratic phases and rational coefficients. The proof below gives the needed graph existence and dimension estimates directly. The constants are extremely small. The construction is asymptotic.

## 1. Statement

There are impossible systems of $O(n)$ products of affine bits on $n$ binary variables, for arbitrarily large $n$, and a constant $\gamma>0$ with the following property. Suppose that outside a set of $E$ exceptional Boolean inputs,

$$
D=\sum_{j=1}^S b_j g_{i_j}(x)\mathbf1_{A_j}(x)(-1)^{Q_j(x)}
\pmod {2^{r+1}},
\quad r=\nu_2(D),
$$

where $D$ is a positive integer, $b_j$ are integers, $g_i$ are the listed failures, $A_j$ arbitrary binary affine flats and $Q_j$ binary polynomials of degree at most two. If $r\le \gamma n$ and $E<2^{\gamma n}$, then $S\ge2^{\gamma n}$. This holds also for the positive exact-one translation in Section 7. The congruence is pointwise. No bound on the odd part of $D$ is needed.

## 2. A graph with two deletion properties

Use a simple graph on $N=2h$ vertices of maximum degree 64 and minimum degree 32 such that every nonempty set of size $s\le N/2$ has more than $2s$ crossing edges.

**Existence.** Superpose 64 independent uniform perfect matchings between two sides of size $h$. The probability of any edge occurring at least three times is at most $h^2\binom{64}{3}/h^3=o(1)$. For a fixed set with side sizes $a\le b$ and $a+b=s\le h$, a boundary of size at most $4s$ with multiplicities requires at least $30s$ internal edges. Thus $a\ge 30s/64$ and $b\le17s/32$. There are at most $32s$ edge positions at the smaller side. For any $30s$ specified positions the probability that all land in the larger part is at most $(b/h)^{30s}$, by sampling without replacement in each matching. When the smaller side is the right side use inverse matchings. Taking a union bound over choices of positions and sets gives for size $s$ at most

$$
\binom{2h}{s}\binom{32s}{2s}(17s/(32h))^{30s}
\le [2e(16e)^2(17/32)^{30}(s/h)^{29}]^s.
$$

The constant in brackets before $(s/h)^{29}$ is less than $0.001$. Summing gives $o(1)$ by splitting at $\sqrt h$. Choose a successful graph and collapse double edges. This preserves the required lower bounds on degree and boundary.

Two consequences follow.

1. After deleting $z<N/33$ vertices there is a component with more than $N/2$ vertices. Otherwise the sum of the remaining components' boundaries would exceed $2(N-z)$ but be at most $64z$. The majority component shrinks monotonically under further permitted deletions.
2. Delete the union of two sets, each with its own centers at pairwise graph distance at least three. Every surviving vertex has at most two deleted neighbors. The remainder is connected if nonempty, since a component of size at most $N/2$ would have boundary at most twice its size.

## 3. Binary coordinates for a ternary contradiction

Orient the edges arbitrarily, with outgoing-minus-incoming incidence matrix $M$ over $\mathbb F_3$. Require $My=b$ on ternary edge values $y$, where $b$ has one unit charge. Summing the rows gives a contradiction. At a vertex $u$ of degree $d$, the legal assignments of its incident edges, called its star, are the $3^{d-1}$ assignments satisfying that row. Write $d_u=M^\top e_u$.

For the coordinate construction alone use $\mathbb F_4$ with primitive cube root $\omega$. The characters $\chi_f(y)=\omega^{f\cdot y}$ of the star, one per class modulo the span of $d_u$, are a basis on its legal assignments. Parameterize the legal assignments by $d-1$ free trits and use character orthogonality. Choose representatives in opposite pairs, taking actual single-edge labels for the two nonzero classes per edge. For each opposite pair use the two binary coordinates

$$
\mathrm{Tr}(\chi_f),\quad \mathrm{Tr}(\omega\chi_f),
\qquad \mathrm{Tr}(z)=z+z^2.
$$

The two coordinates are an invertible linear transformation of $\chi_f,\chi_{-f}$ on all edge values. Share both single-edge coordinates between the endpoints. The number of formal bits is

$$
v=\sum_u(3^{d(u)-1}-1)-2|\mathrm{Edges}|=\Theta(N).
$$

They are independent formal input bits. Their interpretation as edge functions is solely a proof device. On legal stars the constant and local coordinates form an invertible binary table, so the indicator of each legal word is represented there by a unique affine bit $L_{u,\sigma}$. Their XOR is identically one as an affine form. The XOR for a given symbol on a given edge is identically the corresponding affine indicator in its two shared bits. Both identities follow by equality on the invertible table. For the latter, the constant and two shared bits already form a basis on the three possible edge symbols.

Use all failures $L_{u,\sigma}L_{u,\tau}$ for distinct local words. A common zero selects exactly one word per star. The identities force agreement on every shared edge, contradicting the charge. Each failure evaluates to a function of one star that vanishes whenever that star is legal. There are $O(N)$ checks because the degree is bounded. Only this local vanishing property is needed below.

## 4. A linear map over the larger ring

Put $B=\lfloor N/128\rfloor$. Work over

$$
\mathcal R=(\mathbb Z/2^{r+1}\mathbb Z)[w]/(w^2+w+1).
$$

Reduction modulo two gives $\mathbb F_4$ with $w$ mapping to $\omega$. Use the actual zero-one tables for all binary coordinates from Section 3, now taking their values in $\mathcal R$. There is no assumption that characteristic-two trace identities hold in this larger ring. Characters $w^{f\cdot y}$ form a basis on unrestricted ternary edge inputs by orthogonality, since three is a unit.

A label has a cover of size $j$ if every edge of its support touches one of $j$ vertices. Every Boolean monomial of degree at most $B$ evaluates to characters with covers of size at most $B$, by expanding each bit on its star. Call such labels short. Group short labels modulo gradients $M^\top p$. If $f-g=M^\top p$, the potential is constant on the majority component after deleting both covers. Normalize it to zero there. It is unique because the graph is connected. Two choices of covers give the same normalization since their majority components intersect. For triples the normalizations add, by deleting three covers together and using $3B<N/33$.

Map one short representative in each coset to a distinct formal basis vector of a free $\mathcal R$-module. Map the rest by the ratios

$$
P(\chi_f)=w^{p\cdot b}P(\chi_g)
\qquad(f-g=M^\top p).
$$

Here $\chi$ now uses $w$. The additive normalization makes the ratios consistent. Include evaluation of Boolean polynomials in the notation $P$. This is a linear map, with no claim of multiplicativity.

**Local cancellation.** Let $H$ be any function of one star that vanishes on its legal values. Multiplying by any polynomial of degree at most $B-1$ yields zero image. To see this, factor $H=J(\chi_{d_u}-w^{b_u})$ pointwise, setting $J=0$ on legal values. Differences of distinct cube roots are units since $(1-w)(1-w^2)=3$. Expand $J$ on that star and the multiplier on its own covers. The shift by $d_u$ has normalized potential $e_u$ since both labels can include $u$ in their cover. The two terms therefore cancel under $P$. All characters used are short.

## 5. Many independent images modulo two

Assign each nonconstant label class at its center, except that the single-edge classes are assigned only to the edge's tail. There are $v$ labels in total. Select $k$ labels whose centers are pairwise at distance at least three, with $k\le B$. Put $L=(1+64^2)3^{63}$. Choosing one label excludes at most $L$ labels, including itself, by the radius-two ball bound. Consequently there are at least

$$
Q=\frac{\prod_{j=0}^{k-1}(v-Lj)}{k!}
$$

unordered selections whenever $Lk<v$.

**Distinct cosets.** Suppose two sums differ by a gradient. Delete the union of their centers. The remainder is connected by Section 2 and nonempty. Normalize the potential to zero there. The induced graph on the deleted vertices consists only of isolated vertices and separate pairs joined by an edge, since each center has at most one neighbor in the other selection and none in its own. A common center is isolated.

At each isolated center, equality with the gradient on edges to the remainder implies equality of the two local classes, treating an absent label as zero. Thus it is common and identically labeled. At a paired center the label, up to sign, equals a multiple of the local incidence row away from the joining edge. Hence it must be in a nonzero single-edge class on that edge. Both endpoints would have to own such a class, contradicting the unique tail convention. Thus the selections coincide.

Modulo two each chosen character is a linear combination of its two binary trace variables on all edge assignments. The products from the selections have independent images since their cosets differ. Therefore the map on ordinary Boolean monomials of degree at most $k$ has at least $Q$ independent columns over $\mathbb F_4$. Choose a maximal independent subset of these monomial columns. Let its size be $q\ge Q$. Any integer combination of the chosen monomials with an odd coefficient has nonzero image modulo two.

## 6. An integer multiplier that removes the expensive terms

Let $t=2Lk$ and $k=\lfloor B/(4L+10)\rfloor$. Assume $r$ small enough that $k+t+2r+1\le B$. All Boolean polynomial representatives here are multilinear. They are unique over the ring by subset inversion.

**Degree estimates.** Modulo $2^{r+1}$ a product of $j$ affine bits has integer multilinear degree at most $j+r$. Indeed an XOR of bits is the sum over nonempty subsets of their products with coefficients $(-2)^{s-1}$ for subset size $s$, with complements handled by subtraction from one. For a binary quadratic $Q_j$, the sign $(-1)^{Q_j}$ is a product of $1-2m$ over its Boolean monomials $m$. Spending $s$ factors of two on these terms raises degree by at most $2s$. Thus a codimension-at-most-$t$ flat indicator times the sign has degree at most $t+2r$, using independent defining equations and the shared budget of $r$ factors of two.

Discard the empty supports and temporarily set aside terms whose specified flat $A_j$ has codimension greater than $t$. We construct a multiplier $f$ that vanishes on all set-aside flats and the exceptional points modulo $2^{r+1}$. Seek an integer combination of the $q$ monomials from Section 5.

On each set-aside flat use affine coordinates on at most $v-t-1$ free bits. Restrict each chosen monomial and compute its ordinary integer multilinear coefficients. All coefficients above degree $k+r$ vanish modulo $2^{r+1}$ by the first degree estimate. Impose **integer homogeneous equations** for the remaining coefficients to be exactly zero. Each flat costs at most

$$
H_r=\binom{v-t-1+k+r}{k+r}
$$

equations, counting even ordinary monomials up to degree $k+r$. Each exceptional point costs one equation. If $S H_r+E<Q$, a nonzero rational null vector exists. Clear denominators and divide by the gcd of its integer components. The primitive vector still satisfies the integer equations and has at least one odd component. This step avoids any inference from dimension alone about primitive kernels over a ring. The higher coefficients already vanish modulo $2^{r+1}$ for every individual monomial. It follows that the resulting $f$ vanishes on all required inputs modulo $2^{r+1}$, yet $P(f)$ is nonzero modulo two.

Multiply the asserted congruence by $f$. It now holds everywhere, and all set-aside terms vanish. Each remaining term is a local failure times a multiplier of degree at most $k+t+2r\le B-1$. Section 4 kills the right side. On the left $DP(f)$ cannot vanish modulo $2^{r+1}$ because $D$ is an odd multiple of $2^r$ and some coordinate of $P(f)$ survives modulo two. This contradiction proves

$$
\boxed{S H_r+E\ \ge\ Q.}
$$

**Scale.** At $r=0$,

$$
Q/H_0\ge \left(\frac{v-Lk}{v-(2L-1)k}\right)^k=2^{\Omega(N)}.
$$

Indeed $k=\Theta(N)$ and $v=\Theta(N)$ with fixed constants, and $L>1$. Also $H_r/H_0\le(1+v/k)^r$. Choose a sufficiently small constant times $N$ for the upper bound on $r$, retaining both the degree budget and $Q/H_r\ge 2^{\Omega(N)}$. Since $H_r\ge1$, exponentially few exceptions relative to $Q$ leave an exponential lower bound on $S$. Taking $n=v$ and reducing the constant gives Section 1.

## 7. Transfer and scope

Use the [earlier positive exact-one translation](factored_lower_bound.md#6-transfer-to-the-actual-exact-one-input) at each bounded-degree star. Use constants, complements and disjoint sums to require one legal word and shared edge-symbol bits. Keep the original $v$ coordinates recoverable: each is the XOR of the word flags where that coordinate is one, by the invertible legal-star table. The substitution of affine flags, shared symbols and private sum wires is therefore injective on the entire formal cube. The word lists and shared identities work for every degree used here.

Under substitution the odd-parity failures of the triples are identically zero, and the product failures depend on one star and vanish when that star is legal. Each support pulls back to a flat or the empty set, and each quadratic phase remains quadratic. Injectivity ensures that at most $E$ exceptional words pull back. The number of variables and checks remains $O(N)$ and the substitution has domain dimension $\Theta(N)$. Reapply Sections 4–6 to these local failures. One can also retain just the affine-parameterized parity solution space because the substitution lies in it.

The graph contradiction is easy to decide when supplied in its network description, by summing the ternary demands. This bounds the specified certificate representation on the input equations. It gives no lower bound for algorithms allowed to change the representation arbitrarily, derive new checks, or use unrestricted rational fits. No assumption about P, NP or BQP enters the proof.
