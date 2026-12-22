# A common quadratic basis for the unrestricted certificate problem

[The cost of forcing one quadratic basis](merge_cost.md) · [Checks](merge_cost_checks.py)

[Implementation](quadratic_basis.py) · [Checks](quadratic_basis_checks.py) · [Minimum term count](universal_terms.md) · [Fourier lower bound](parity_cost_proof.md)

**Research draft for independent review.** We give a deterministic, reversible conversion with at most a factor of nine in term count. It works on any supplied list. It also gives a bound on how many different quadratic parts and support directions a short refutation must use on the project's Fourier-hard inputs. We do not have a polynomial upper bound on the minimum length.

## 1. Two results

Work on $n$ bits. A failure $g_i=A_iB_i$ is the product of two affine binary forms. Write $\chi_Q=(-1)^Q$. A list of $s$ weighted columns has

$$
F=\sum_j a_j g_{i_j}\mathbf1_{H_j}\chi_{Q_j},\qquad
U=\sum_x |1-F(x)|^2.
$$

Here $Q_j$ can use every pair of original bits, $H_j$ is any affine flat, and weights are arbitrary rationals. A successful list has $U<1$. Absorb the two equations $A_{i_j}=B_{i_j}=1$ into $H_j$ to get its effective flat. Drop empty and zero terms. Write $D_j$ for its direction and $P_j$ for the polar form of $Q_j$ **restricted to that direction**. The polar form of $Q$ is the alternating bilinear form $Q(v+w)+Q(v)+Q(w)+Q(0)$ over $\mathbb F_2$.

**Theorem 1.** Let $N=n+(n\bmod 2)$, $h=2^{N-n}$. On $N$ bits choose one nonsingular quadratic twist $T$ and put $t=W\chi_T$, where $W$ is the orthogonal Walsh transform. Here nonsingular means that the polar matrix is invertible. Then $t$ is itself a quadratic sign. Replace a column by a pure quadratic sign followed by a fixed projection $\Pi_i$ determined solely by the original check, as defined below. Let $p(I)$ minimize the number of these projected signs over choices of $T$ and lists with total squared error below $h$ against $t$. For the original minimum $s(I)$,

$$
\boxed{s(I)\le p(I)\le 9s(I).}
$$

Both conversions on given lists are deterministic and polynomial in the list and input lengths. The forward direction preserves the error exactly up to the replication factor $h$. No phase rank, support, overlap, sign or precision restriction is needed. The projection is essential. Simply allowing arbitrary signs to approximate a sign would discard the content of the problem.

**Theorem 2.** Let $b=1+\#\{(D_j,P_j)\}$, counting distinct pairs. For any successful list with $s\ge1$, a subset of its terms, **keeping the same weights**, has total squared error below two and at most

$$
\boxed{(1000\, b s)^{2b}}
$$

nonzero Fourier positions after grouping by original check. For the [impossible systems with an exponential parity lower bound](parity_cost.md), this gives

$$
b\log_2(1000\,b s)=\Omega(n).
$$

In particular polynomial-size lists on those inputs would require $\Omega(n/\log n)$ different pairs. Changing only offsets, linear parts, or coefficient precision cannot achieve this diversity. The bound counts pairs, so changing the support directions alone can contribute. It does not require all the quadratic polynomials to be different.

## 2. One projection per failure

Extend functions constantly to the extra bit if there is one. Define

$$
(Wf)(y)=2^{-N/2}\sum_x(-1)^{x\cdot y}f(x),\qquad
L_T f=W(\chi_T f).
$$

Write $A_i(x)=u\cdot x+\alpha$, $B_i(x)=v\cdot x+\beta$ and $\tau_u f(y)=f(y+u)$. Multiplication by an affine sign becomes a signed translation under $W$. Since the twist commutes with multiplication by every check,

$$
L_T g_i L_T^{-1}=\Pi_i=
\tfrac14(I-(-1)^\alpha\tau_u)(I-(-1)^\beta\tau_v),
$$

where $g_i$ on the left denotes multiplication. This includes constant factors and dependent masks. A projected sign is a sum of at most four signs with **the same polar form**, because translation changes only affine terms. All coefficients and the target are real.

For a flat $z+D$ of dimension $d$, let $r$ be the polar rank on $D$ of its sign polynomial after twisting. Its Walsh image is a scalar times a quadratic sign on a flat of codimension $d-r$. To see this, parameterize the input flat by $d$ free bits. Eliminate each coupled pair using

$$
\sum_{a,b\in\{0,1\}}(-1)^{ab+aU+bV}=2(-1)^{UV}.
$$

Here $U,V$ are affine in the other bits and frequency coordinates. This removes a rank-two block by an invertible change of variables. The remaining $d-r$ uncoupled bits impose independent affine equations on $y$ because their directions in the original flat are independent. The scalar is $2^{d-r/2-N/2}$. In particular the nonsingular full-cube target has scalar one. For a fixed direction and restricted polar form use the same coordinate basis and elimination order. Changes to the offset or linear part then change only affine terms and equation constants. A common extension of the resulting quadratic part to the full frequency cube is possible within each such group.

Expand the remaining $k=d-r$ equations by $\mathbf1[e=0]=(1+\chi_e)/2$. This gives $2^k$ pure signs with a common polar form. Each original column was supported on its named failure. Its transformed vector is therefore fixed by $\Pi_i$, so applying $\Pi_i$ to each expanded sign preserves their sum. Orthogonality gives transformed error $hU$.

In reverse apply $L_T^{-1}$ to each projected sign. The same elimination gives one signed flat, twisted back and multiplied by its named failure. If an extra bit was added, retain the cheaper slice. Its error is below one because the sum over the two slices is below two. The fixed-coefficient errors on both slices can be computed by the [existing exact Gram sums](rank_bridge.py). This proves soundness and the first inequality.

## 3. Choosing one twist for all terms

For a uniform binary alternating matrix $M$, its restriction to any fixed $d$-space is uniform alternating, by extending a basis. Adding any fixed polar form preserves uniformity. For each nonzero vector in that space its probability of being in the radical is $2^{-(d-1)}$, by using that vector as the first basis element. Thus

$$
\mathbb E 2^k=1+(2^d-1)2^{1-d}<3
$$

for positive $d$, and the value is one in dimension zero. Give the full-space target weight $3s$ and each effective column weight one. The expected weighted sum of radical sizes is strictly below $12s$. In even dimension a singular alternating target has nullity at least two, contributing at least $12s$ on its own. Any choice meeting the expectation bound therefore gives a nonsingular target and fewer than $9s$ expanded signs. For an empty list use the same procedure with target weight three.

### Deterministic conditional expectations

Expose above-diagonal entries in lexicographic order. Keep whichever bit value has smaller conditional expectation. Here are details on computing it without enumerating vectors. At a prefix the remaining random edges are a clique on coordinates $C$ after the current row $i$ and a star from $i$ to $J\subseteq C$. For a fixed direction $D$, let $B$ include the fixed phase and revealed twist entries, with unrevealed entries set to zero. Write $R$ for the random remaining matrix and $v_S$ for coordinate projection.

For fixed $v\in D$, $Rv$ is uniform on its linear image. In the table $E_S$ denotes the coordinate space on $S$.

| Condition | Image of $Rv$ |
|---|---|
| $v_J\ne0$ | $E_{C\cup\{i\}}\cap v^\perp$ |
| $v_J=0$, $v_C\ne0$ | $E_C\cap v^\perp$ |
| $v_C=0$, $v_i=1$ | $E_J$ |
| $v_C=0$, $v_i=0$ | zero |

For the first two rows the clique alone produces all vectors on $C$ perpendicular to $v_C$. A star edge to a nonzero position supplies the extra dimension in the first row. In the second row every star contribution is already in the clique image. The last two rows follow directly from the star.

For each row take $S$ to be the displayed coordinate set, empty in the last case. Put $K=D\cap E_S^\perp$. Restrict the image to linear functionals on $D$. It has dimension $\dim D-\dim K$ minus one in the first two rows, where annihilating $v$ adds one condition. In those rows $v\notin K$. In every row the required functional $Bv$ is attainable precisely when it annihilates $K$, since $v^\top Bv=0$ automatically. This is a linear test on $v$ with a fixed basis of $K$. Count vectors passing it and the row conditions by binary elimination, using subtraction for each nonzero test. Multiply by two to the negative image dimension and sum over rows. The result is the required expected radical size. Impossible rows contribute zero.

All intermediate counts have polynomial bit length. Taking the cheaper branch at each entry cannot increase the total expectation. The final expansion has linear length even though some trial matrices could have exponential cost. This completes Theorem 1.

## 4. Merging nearby quadratic bases

For any alternating polar matrix $P$ choose a quadratic $q_P$ with that polar form. The vectors $2^{-N/2}\chi_{q_P+\ell}$ with homogeneous linear $\ell$ are an orthonormal basis. For two such bases with rank distance $d=\operatorname{rank}(P+Q)$, each cross inner product is zero or has magnitude $2^{-d/2}$ by Section 2. Hence each basis vector expands in exactly $2^d$ vectors of the other basis.

Use Section 3 and group the transformed **whole original columns** by $(D_j,P_j)$, with the target in its own group. A group of width $w$ comes with a list of $w$ basis vectors spanning its members. Label each basis vector by its check or the target. Count the same vector with different labels separately. Preserve the labels when expanding into another basis, so each member is spanned by the positions of its own label. Keep individual members even if their weighted sum is zero. Initially there are at most $b$ groups, each of width at most $36s$ by the four translations. The target starts at width one. This argument uses the existence of common extensions within each group, independent of the implementation's choice of coordinates.

Merge any two groups of widths $u,v$ and centers $P,Q$ for which

$$
2^d\le 4b^2uv.
$$

For every even $0\le k\le d$ there is an intermediate center at distances $k,d-k$. Indeed split the alternating difference into independent rank-two blocks by simultaneous row and column elimination, and add the first $k/2$ blocks to $P$. The merged width is at most

$$
u2^k+v2^{d-k}\le 10buv
$$

for a suitable choice. Take the first even $k$ where the first summand reaches the second, or the last if it never does. If one dominates throughout, the chosen sum is at most $2\max(u,v)$. Otherwise the ratio at crossing is at most 16, and the geometric mean is at most $2buv$, giving the stated bound. This balancing keeps the product cost linear in each old width.

Each merge reduces the number of groups. A group obtained from $a$ original groups has width at most $(10b)^{a-1}(36s)^a$. In particular all final widths are bounded by $M=(1000 b s)^b$. This is a counting argument. Expanding the intermediate lists need not be efficient.

At termination, vectors $f,g$ from distinct group spans satisfy

$$
|\langle f,g\rangle|\le\sqrt{uv}\,2^{-d/2}\|f\|\|g\|
<\frac{\|f\|\|g\|}{2b}
$$

when both are nonzero. This follows by Cauchy–Schwarz in the two orthonormal bases, after removing duplicates within each spanning list. Assign each whole weighted column to its final group with negative sign and the target to its own final group with positive sign. Let $f_j$ be these group sums. The cross terms and $2ab\le a^2+b^2$ give

$$
hU=\left\|\sum_j f_j\right\|^2\ \ge\
\left(1-\frac{b-1}{2b}\right)\sum_j\|f_j\|^2.
$$

This controls cancellation **between** final groups even for arbitrarily large coefficients. Keep just the group containing the target. Its residual norm squared is below $2h$. Inverting gives a subset of the original terms with $U'<2$, since all members came from extended functions constant in the added bit.

Finally let the retained group have width $w$ and rank distance $e$ from the initial target basis. The target itself belongs to its span, so $2^e\le w$ by the exact expansion count. Express the group's spanning list back in the target basis. This uses a common set of at most $w2^e\le w^2$ positions. Each target-basis vector is proportional to $t(y)(-1)^{\ell(y)}$. Under inverse Walsh the modulation translates $\chi_T$ by the mask of $\ell$. Untwisting leaves an affine sign since a first difference of a quadratic is affine. Restrict the extra bit to zero if present. Since we kept labels throughout, at most $w2^e\le M^2$ labelled Fourier positions suffice across all checks together. This proves the displayed bound in Theorem 2.

### Using the earlier parity estimate

The earlier [signed-average proof, Sections 3–5](parity_cost_proof.md) excludes even $U'<2$ with at most $2^{cn}$ parity positions on its hard inputs for a fixed sufficiently small $c>0$. To verify the change of threshold, the low-norm functional there satisfies

$$
|\Lambda P_\rho R|\le Lq^{-(m-N_0+1)/2}\sqrt{U'},
$$

where $N_0,m$ count graph vertices and edges, and $q$ is the graph alphabet. The prefactor tends to zero exponentially by the same choice of interpolation constant. For large graphs the bound stays below one half. A seed killing every listed parity position exists by the same union bound. It gives $\Lambda P_\rho R=1$ since it preserves the constant. For a grouped contribution supported on $g_i$, multiply its Fourier expansion by $g_i$ before using this argument. This preserves its value and uses the same list of labelled positions. Hence $(1000bs)^{2b}>2^{cn}$, proving the claimed tradeoff.

## 5. What the argument leaves open

This is a statement about the entire original dictionary. A short list would give a short sum of four-shift projections of pure quadratic signs in one coordinate system. Conversely every such successful sum gives a legal original list. The search for a twist and signs still depends on the instance. The deterministic choice in Section 3 takes an **existing list** as input.

The merging argument has a specific limit. It pays a product of widths when joining two bases. With $b$ growing like $n/\log n$ and $s$ polynomial, the resulting parity count can already be exponential. The lower bound therefore leaves room for polynomial lists with many different directions or quadratic parts. A bound on errors between separated groups gives no control over the number of columns required inside one large merged group. Neither the lower bound on diversity nor the conversion supplies the missing upper bound. The [previous universal estimates](universal_terms.md) on $S(n)$ still stand. Polynomial certificate existence would imply NP = coNP. Polynomial-time construction would give P = NP via the [existing verification and reduction](rational_transfer.md). Neither conclusion follows here.

## 6. Reproduction

From `research/bqp-cancellation-geometry` run `python -B -m sudoku.quadratic_basis_checks`. The checks compare conditional expectations with explicit completions, compare projected signs pointwise with direct Walsh transforms, invert weighted lists and test intermediate polar ranks and width bounds. The finite checks test the algebra and code. They do not establish the asymptotic claim. The frozen solver is unchanged.
