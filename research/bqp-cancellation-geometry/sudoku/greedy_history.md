# What greedy selection forces at large rank

[Progress over greedy intervals and a slow fitted start](greedy_windows.md) · [Checks](greedy_windows_checks.py)

[Exact checks](greedy_history_checks.py) · [Reachability](greedy_reach.md) · [Progress question](merge_cost.md#5-a-quantitative-next-test-in-the-original-representation)

**Research draft for independent review.** We give an exact trajectory law, classify its ties, and prove a more general lower bound on the next fractional drop. All results use the full dictionary and exact refitting. The universal progress inequality remains open. The new bound can remain polynomial when the selected checks already involve all the variables. We also prove that the new bound itself becomes superpolynomially weak on certain reachable histories. This distinction prevents a misleading conclusion about the greedy algorithm.

## 1. Setup and statements

Use uniform probability on the binary cube for inner products throughout this note. Write $g_i=A_iB_i$ for a failure with two affine binary factors. A legal column is a quadratic sign on an affine flat inside a named failure. Rescaling a column does not change its span. Use $P_s$ for projection onto the first $s$ selected columns and set

$$
r_s=(I-P_s)1,\quad \rho_s=\|r_s\|^2=2^{-n}U_s,\quad
V_s=\operatorname{span}(1,\text{first }s\text{ columns}).
$$

The stopping rule is still $U_s<1$. Greedy selection maximizes the fractional drop $\gamma_s=(\rho_s-\rho_{s+1})/\rho_s$ after refitting. We consider impossible inputs, meaning the $m$ failures cover the cube.

Call a step a **two-direction step** if the linear parts of the two named factors increase the rank of all previously named factor directions by two. Record a witnessing name if several are possible. The [averaging invariant](greedy_reach.md#2-an-invariant-of-actual-greedy-runs) ensures that each chosen column depends only on the directions named up to that step.

**Theorem 1.** If the first $s$ steps are two-direction steps, then for every greedy tie choice realizing this history,

$$
\boxed{\rho_s=\frac{3}{s+3}.}
$$

If step $s+1$ is also of this kind, its fractional gain is exactly $1/(s+4)$. Even when the next step is unrestricted, $\gamma_s\ge1/[m^2(1+3s)]$ while a step is needed. Section 4 constructs actual greedy runs reaching rank $n$ in this regime. Such steps alone cannot finish the general proof, since independent pairs can all pass simultaneously.

**Theorem 2.** Group the newly introduced coordinates in order of first appearance. For a general trajectory, at each step average the new column over the coordinates introduced at that step. Count a step in $b$ if this average lies outside the previous $V$. When no coordinates are introduced the average means the column itself. With

$$
C(k)=2k\prod_{j=2}^k(1+\lfloor 2\log_2(2j)\rfloor),
$$

the following estimate holds at any reached state with $U_s\ge1$:

$$
\boxed{\gamma_s\ge\frac{1}{m^2(1+3n) C(b+1)}.}
$$

Section 5 gives a finer bound that counts contributions separately in orthogonal subspaces. No routine for efficiently maximizing over the whole dictionary is assumed.

## 2. A dual vector for independent pairs

A **unit signed flat** is a binary quadratic sign restricted to an affine flat and normalized to norm one. This term does not require a failure label.

We use the following elementary property. Split the coordinates into $x$ and a block $y$, and expand a unit signed flat $S$ as $\sum_a S_a(x)(-1)^{a\cdot y}$. Each nonzero $S_a$ is proportional to a unit signed flat. The nonzero indices form an affine set of some size $t$, and the norms of those coefficients are all $1/\sqrt t$. To see this, sum over the bits of $y$ one at a time, keeping the frequency bits $a$ as variables. An affine pivot gives substitution and a scalar factor. A free summed bit imposes the vanishing of its affine coefficient in the quadratic sign. Thus the joint result on $(x,a)$ is one scaled signed flat. All nonempty fibers over $a$ have equal size, and Parseval gives the normalization. The same argument works for any block length.

For a two-direction prefix choose factor coordinates $y_j\in\mathbb F_2^2$ translated so the named failure is $g_j=1[y_j=0]$. Number these checks by selection order. The block coordinates are jointly independent. Because the new column is zero unless $y_j=0$, it can be written up to scale as

$$
g_j F_j(y_1,\ldots,y_{j-1})
$$

for a unit signed flat $F_j$. Put $Z_j=4g_j-1$, the sum of the three nonconstant characters on that pair. Define

$$
h_0=1,\qquad c_j=\langle h_{j-1},F_j\rangle,\qquad
h_j=h_{j-1}-\tfrac{c_j}{3}Z_jF_j.
$$

Each increment is orthogonal to functions of the earlier blocks. Since $\mathbb E g_j=1/4$ and $\mathbb E Z_j g_j=3/4$, the new vector annihilates the new column. Inductively $h_j$ annihilates the entire selected span and has mean one.

**Key estimate.** Every unit signed flat $S$ on the first $j$ blocks satisfies $|\langle h_j,S\rangle|\le1$. This is immediate for $j=0$. Inductively $|c_j|\le1$. Expand $S$ in its last pair. If the zero frequency occurs, the induction hypothesis for that coefficient and Cauchy–Schwarz for the others give

$$
|\langle h_j,S\rangle|\le\frac{1+(t-1)/3}{\sqrt t}\le1
\qquad(t=1,2,4).
$$

If zero is absent the bound is $\sqrt t/3\le1$. This handles arbitrary cross terms in the quadratic and arbitrary affine support.

Now $\|Z_j\|^2=3$, so

$$
\|h_s\|^2=1+\tfrac13\sum_{j=1}^s c_j^2\le1+s/3,\qquad
1=\langle h_s,r_s\rangle\le\|h_s\|\sqrt{\rho_s}.
$$

This proves $\rho_s\ge3/(s+3)$ even for these ordered columns without the maximum-drop property.

## 3. Greedy equality and the exact choices of signs

If a check $g$ with two new directions is selected next, the plain indicator $g$ was available. Its innovation is $(g-1/4)+r_s/4$, with squared norm $(3+\rho_s)/16$ and inner product $\rho_s/4$ with $r_s$. Greedy refitting therefore gives

$$
\rho_{s+1}\le\frac{3\rho_s}{3+\rho_s}.
$$

Starting at $\rho_0=1$, the upper and lower estimates coincide at every step of the prefix. In particular $r_s=\rho_s h_s$ and $|c_j|=1$ throughout.

**Tie classification.** Start a tree with the constant sign $1$. At step $j$ take any previous node $T$, use $g_j T$ up to scalar as the new column, and append the sign $T(-1)^{g_j}$ as its child. These are exactly the optimizers among columns on that new check given such a prefix. Another check could still have a larger score. With a prescribed order of independent pairs this gives $s!$ equality histories up to signs, before competition from other checks.

For necessity, the difference $h_j-h_{j-1}$ belongs to $V_j$ by equality. Hence $Z_j F_j$ and $F_j=4g_jF_j-Z_j F_j$ belong to $V_j$. The latter depends only on the old blocks. Since $g_jF_j$ has a nonzero part orthogonal to the old variables, this forces $F_j\in V_{j-1}$.

Inductively $V_{j-1}$ is spanned by the earlier tree signs. On this space pairing with $h_{j-1}$ is evaluation at an assignment where all earlier checks pass. Both functionals give one on the constant and zero on every earlier selected column. Thus $|c_j|=1$ implies the unit signed flat $F_j$ takes absolute value one there. Its support must be full, since a proper flat has larger normalized magnitude on its support.

The sign depends only on the earlier failure bits. Any binary quadratic constant on those fibers must be a constant plus an XOR of some $g_i$. Indeed, for one block with others fixed, its coefficient of the product of the two bits is constant across all such fixings. Subtract that coefficient times $g_i$. The remaining affine function of the pair is constant on the three passing words, hence constant on all four. Repeat for the other blocks. All patterns of independent failure bits occur, so their distinct parity signs are linearly independent as functions. Therefore $F_j$ equals a previous node up to sign.

Conversely each such node $T$ has norm one, takes value one on the all-pass assignment and differs from the constant by an old-span vector. The innovation of $g_jT$ is $(g_j-1/4)T+r_{j-1}/4$. It has the same score as the plain indicator. Finally $T(-1)^{g_j}=T-2g_j T$ proves the asserted span update.

The normalized residual $h_s$ has an orthogonal expansion using at most $1+3s$ unit signed flats. Use the constant and the three individual nonzero characters of $y_j$ times $F_j$ at each step. The bound for the next unrestricted step follows from Section 5.

## 4. Realizing maximum rank from the empty list

Take $n=2k+2$ bits in consecutive pairs, most significant first. For the top $k$ pairs use one failure per pair at $00$. On the bottom pair use all four possible words as failures, making the input impossible. Compare column vectors lexicographically in increasing assignment order with $-1<0<1$. We show the first $k+1$ steps take the entire zero-word indicators in order, up to overall sign. In particular the selected factor rank reaches $n$. This example verifies reachability, without using any hardness of the underlying input.

Suppose $s$ top pairs are already selected this way. Among checks on as yet unused pairs the best fractional drop is $1/(s+4)$ by Sections 2–3, including translated bottom-pair failures. Indeed the lower bound in Section 2 applies to appending any such column using only the old and new directions. A global maximizer can always be restricted to those directions by the averaging invariant.

For $s>0$, a competing global maximizer on a used check has the form $g_i H$ on the selected pairs, with $H$ a unit signed flat on the other $s-1$ pairs. Put $\mu=\mathbb E H$ and $w=\langle H,\sum_{j\ne i}Z_j\rangle$ over those pairs. The squared norm of its innovation is at least $3(1-\mu^2)/16$, from the component $(g_i-1/4)(H-\mu)$ orthogonal to every old column. Since $h_s=1-\sum_j Z_j/3$, we get $\langle g_iH,r_s\rangle=-\rho_s w/12$. The case $|\mu|=1$ adds no direction.

We have $w^2/(1-\mu^2)\le3$. Indeed the Fourier support of $H$ is a flat of dimension $a$ with coefficient magnitudes $2^{-a/2}$ by Section 2. If it contains zero, each selected pair contributes at most three masks for two dimensions of its intersection with the flat, or one for one dimension. These intersections are independent across pairs. Thus at most $3a/2$ masks contribute and $w^2/(1-\mu^2)\le (3a/2)^2/(2^a-1)\le3$ for $a\ge1$. If zero is absent, at most two masks per pair occur, since three would have XOR zero in the affine flat. The contributing masks are then linearly independent, hence at most $a+1$ in number. Now $w^2\le(a+1)^2/2^a\le3$. The elementary inequalities follow by checking the first three positive values and comparing successive ratios, with $a=0$ immediate in the second case.

The used check therefore gains at most $\rho_s/9<1/(s+4)$. Among unused checks, taking the full negative indicator on the highest remaining pair is lexicographically first. On a fixed support it takes the smallest allowed value everywhere. A bottom check for a nonzero word misses the origin. Between zero-word checks the highest pair stays zero longest in increasing assignment order. This proves the induction.

## 5. A bound when directions are reused

Here are two useful facts about representing a vector by unit signed flats. The representing flats here need no failure labels.

**From a representation to progress.** Suppose $r_s=\sum_j a_j S_j$ and $\sum_j|a_j|\le A\|r_s\|$. Some failure $g$ has $\langle r_s,g r_s\rangle\ge \rho_s/m$ by coverage. Multiplying each $S_j$ by $g$ gives zero or a rescaled legal column of norm at most one. Its innovation has norm at most one as well. Hence

$$
\rho_s/m\le\sum_j |a_j|\,|\langle r_s,g S_j\rangle|
\le A\rho_s\sqrt{\gamma_s}.
$$

This gives $\gamma_s\ge1/(m^2 A^2)$. An orthogonal expansion into $l$ unit signed flats has $A^2\le l$. In particular this proves the last assertion of Theorem 1. The norm of the residual may be arbitrarily small in this argument.

**Cost of a span of $k$ signed flats.** Every vector in the span of at most $k$ unit signed flats has some representation by unit signed flats with $A^2\le C(k)$ as in Theorem 2. A representation using different flats is allowed. We prove this estimate directly.

If all pairwise absolute inner products are at most $1/(2k)$, then the squared norm of a combination is at least half the sum of squares of its coefficients by the cross-term bound. Cauchy–Schwarz gives $A^2\le2k$. Otherwise take a pair with larger overlap. By an affine change of coordinates, multiplication by a quadratic sign and a Walsh transform on just the free coordinates of the first flat, send it to the unit point vector at zero. Each operation and its inverse preserves the dictionary of unit signed flats by Section 2. Use the orthogonally normalized partial Walsh transform in this argument.

The second flat now contains the origin and has dimension $a$ with $2^{-a/2}>1/(2k)$, so $a\le\lfloor 2\log_2(2k)\rfloor$. Choose $a$ linear coordinates separating all its points. Partition by the first one in these coordinates, with an additional part for all zero. On each part the two distinguished vectors restrict to a span of dimension at most one. Indeed the point vector vanishes outside the all-zero part, and on that part the second flat meets it only at the origin. Restricting the other vectors preserves the dictionary up to scaling. Each resulting vector is thus in a span of at most $k-1$ signed flats. Apply induction to each vector on the ambient cube. The parts are orthogonal before decomposing, so Cauchy–Schwarz gives a total squared coefficient-sum factor at most $(a+1)C(k-1)\le C(k)$. The case $k=1$ is immediate. This argument also covers proportional pairs.

### Applying the estimates to the previous choices

Use independent coordinates in order of first appearance. When step $j$ adds $d_j'$ new directions, $d_j'\in\{0,1,2\}$, put them in one block. For this section decompose functions into the constant part and the parts indexed by a nonempty new block and one of its nonzero frequencies. Such a part is a function of earlier blocks times that single character on the given block, independent of later blocks. These subspaces are mutually orthogonal by the last nonzero block. Their number is

$$
L=1+\sum_j (2^{d_j'}-1)\le1+3n.
$$

A projection of any signed flat onto one part is zero or a rescaled signed flat. Average out later blocks, take the indicated Fourier coefficient in this block and multiply by the character. The averaging invariant and Section 2 justify each operation.

For each column whose average over its new block belongs to $V_{j-1}$, subtract the average from that column. This change preserves all augmented prefix spans by induction. The modified column now contributes only to parts of its own block. Every other column is left intact. Count these other columns in $b$. On any one part there is at most one contribution from the modified columns and at most $b$ from the unchanged ones. Since $r_s\in V_s$, its projection there is in a span of at most $b+1$ signed flats, with the constant part treated separately.

More precisely let $k_\lambda$ be the rank of the nonzero projected spanning vectors in part $\lambda$, including the constant generator. Let $r_\lambda$ be the projected residual. Applying the span estimate separately and using orthogonality gives

$$
\left(\sum_\lambda \sqrt{C(k_\lambda)}\|r_\lambda\|\right)^2
\le \rho_s\sum_{\lambda:r_\lambda\ne0} C(k_\lambda)
\le\rho_s L C(b+1),
$$

where zero residual parts are omitted throughout. This bounds the square of the total absolute coefficient sum. The progress estimate proves Theorem 2 and also gives the sharper denominator $m^2\sum_{\lambda:r_\lambda\ne0} C(k_\lambda)$. No expansion into the exponentially many assignments is required by the mathematical bound.

### Why this leaves a genuine gap

The sharper estimate guarantees inverse-polynomial progress when the ranks of the occupied parts are bounded, even at full factor rank. It also suffices when the largest such rank $k$ satisfies $k\log\log(k+3)=O(\log(n+m+2))$, by the product formula. Every initial two-direction step has average in the preceding augmented span by Section 3.

After the rank stops growing, the average in the definition of $b$ is just the new column. A positive-drop column in $V_{j-1}$ at that point would complete the fit exactly, since its component outside the previous selected span is a nonzero multiple of the residual. All other positive-drop steps at fixed rank increase $b$. Distinct columns can have independent projections on the same earlier part. The current proof gives no uniform bound on their ranks or on the coefficient cost of the *actual* projected residual there. The large value of an upper estimate on coefficient cost is not a lower bound on the true cost.

## 6. Why bounding the ranks alone cannot finish the proof

There are actual greedy trajectories on which a large projected rank is unavoidable even if one ignores parts of the space where the residual is zero. This obstruction holds for **every** tie choice on the following family. It applies to the numerical guarantee derived above. It gives no upper bound on the true fractional progress.

Use the [private-point construction](universal_terms.md#lower-bound). Take two lists of binary affine bits of lengths $a,b$ as equal as possible with $a+b=n+2$. In each list take independent free bits followed by one XOR their sum, so both lists have odd parity. Use all $m=ab$ pairwise products across the lists as failures. They cover the cube, and each has a private point obtained by realizing unit vectors in the two lists. Until a named check appears its private point has residual one. Thus at least $m$ steps must occur. Set $T=m-1=\Theta(n^2)$ so that all states from time zero through $T$ satisfy $U_s\ge1$ and all intervening steps have positive drop. This input has an exact $m$-term certificate, using the alternating sign of the previous failures, since an odd number fail at every point.

Fix any such trajectory. Use its coordinate blocks through time $T$ to define one orthogonal decomposition for all earlier times. Later blocks make no difference to earlier vectors because those vectors are independent of their coordinates. Write $k_{\lambda,s}$ for the rank of the projection of $V_s$ into part $\lambda$. This rank is nondecreasing in $s$ since the spaces $V_s$ are nested. The spanning-vector count in Section 5 uses exactly this rank. There are $L\le1+3n$ parts.

Choose $D=\lfloor T/(2L)\rfloor=\Omega(n)$ for all sufficiently large $n$. For each part keep its projected span at the last time up to $T$ when its rank is at most $D$, or the zero space if there is no such time. Let $E$ project onto the direct sum of these retained spaces. It has rank at most $LD\le T/2$. At time $s$ define

$$
\epsilon_s=\frac{1}{\rho_s}
\sum_{\lambda:\, k_{\lambda,s}>D}\|r_{\lambda,s}\|^2,
$$

setting it to zero if the residual is zero. By nesting, $\|(I-E)r_s\|^2\le \epsilon_s\rho_s$.

The normalized successive differences satisfy

$$
q_s=\frac{r_s-r_{s+1}}{\sqrt{\rho_s\gamma_s}},\qquad 0\le s<T.
$$

They are orthonormal. Each difference lies in the newly added orthogonal direction of the selected column span. Bessel's inequality gives

$$
\frac T2\le\sum_{s<T}\|(I-E)q_s\|^2
\le\sum_{s<T}\frac{2(\epsilon_s+\epsilon_{s+1})}{\gamma_s}.
$$

For the upper bound use the squared triangle inequality and $\rho_{s+1}\le\rho_s$. In particular, some $s<T$ satisfies $\max(\epsilon_s,\epsilon_{s+1})\ge\gamma_s/8$.

**Consequence for the bound.** Even if the proof uses the actual energy of each part, its proposed numerical guarantee

$$
G_t=\frac{\rho_t}{m^2\big(\sum_{\lambda:r_{\lambda,t}\ne0}
\sqrt{C(k_{\lambda,t})}\|r_{\lambda,t}\|\big)^2}\le\gamma_t
$$

must become very small. At a time $t\in\{s,s+1\}$ with $\epsilon_t\ge\gamma_s/8$ the denominator sum gives $G_t\le8/[m^2 C(D+1)\gamma_s]$. Since $G_s\le\gamma_s$,

$$
\boxed{\min(G_s,G_t)\le\frac{\sqrt8}{m\sqrt{C(D+1)}}.}
$$

This decays faster than every inverse polynomial in $n$ although $s,t\le m=O(n^2)$. The same argument applies to a valid bound of this form with any nondecreasing superpolynomial cost in the projected rank. Consequently even energy weighting cannot repair this particular argument by itself. A proof using Section 5 would have to estimate the cost of the actual projected residual more accurately than the worst-case cost charged to its entire span, or obtain a sufficiently small cost function. A different lower bound on progress could also succeed.

The fixed-rank and two-direction results survive this test. The universal progress conjecture remains unresolved. In particular a tiny $G_t$ is consistent with a large $\gamma_t$, and this proof does not produce a slow greedy trajectory.

## 7. Reproduction

From `research/bqp-cancellation-geometry` run `python -B -m sudoku.greedy_history_checks`. Tests enumerate signed flats through four variables, check partial Walsh projections, check all equality histories for three prescribed pairs, verify eight orthogonal updates on the private-point system, and exhaust legal choices for the lexicographic construction through six variables. These are finite checks of the identities and examples. The general proofs require independent review.
