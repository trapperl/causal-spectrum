# What rational cancellation must pay for on impossible inputs

[Universal bounds on the minimum term count](universal_terms.md) · [Constructor](universal_terms.py) · [Overlap conversion](overlap_correction.py) · [Checks](universal_terms_checks.py)

[Earlier equivalence](rational_transfer.md) · [Lower-bound proof](parity_cost_proof.md) · [Exact compiler](parity_cost.py) · [Checks](parity_cost_checks.py)

**Research draft for independent review.** We can remove every coefficient restriction from a lower bound on the number of parity functions used in a refutation. A short list of quadratic signs can still encode exponentially many such functions. We give an exact example where this happens. The final section puts the earlier denominator constraint and the new parity constraint on the **same** inputs. Existence of polynomial-length lists with unrestricted rational cancellation remains open.

## 1. The test and the new bound

Let $g_i$ be products of affine bits on $n$ binary variables. In a [NO certificate](rank_bridge.md) collect all contributions attached to check $i$ into a function $F_i$, with $F_i=g_i F_i$. The verifier wants

$$
U=\sum_x\left|1-\sum_i F_i(x)\right|^2<1.
$$

In this section allow **any** such functions, even complex-valued. Write their unique normalized Fourier expansions

$$
F_i(x)=\sum_s b_{i,s}(-1)^{s\cdot x},\qquad
b_{i,s}=2^{-n}\sum_x F_i(x)(-1)^{s\cdot x}.
$$

Count positions $(i,s)$ after all cancellation within a check. Keep separate checks distinct.

**Theorem.** Some impossible systems with $O(n)$ checks have a constant $c>0$ such that, for every successful certificate and every set $J$ of at most $2^{cn}$ positions,

$$
\boxed{\sum_{(i,s)\notin J}|b_{i,s}|\ \ge\ 2^{cn}.}
$$

In particular even the largest $2^{cn}$ coefficients cannot account for the necessary parity weight. The coefficients on those positions can be arbitrarily large. The [proof](parity_cost_proof.md) uses the project's idea of moving a defect around a network, with an explicit additional averaging and interpolation argument. It applies to the allowed nonzero residual and makes no assumption about stabilizer rank.

### Translation to the actual list of terms

The implementation permits $a_j g_{i_j}\mathbf1_{A_j}(-1)^{Q_j}$. Intersect the supplied flat with the named failure to obtain the effective flat $B_j$. Drop empty terms. Let $t_j$ be its codimension and $r_j$ the binary rank of the polar form of the quadratic phase on its direction space. These are computable by binary elimination.

One unweighted signed flat has $2^{t_j+r_j}$ nonzero Fourier coefficients, each of magnitude $2^{-t_j-r_j/2}$. Indeed, pass to affine coordinates on the flat. The squared magnitude of the normalized sign transform is the average of its translation correlations times the frequency character. Only translations in the polar kernel contribute. On that kernel the phase difference is linear in the translation, giving squared magnitude $2^{-r_j}$ on the compatible frequencies and zero elsewhere. Extending to the ambient space multiplies amplitudes by $2^{-t_j}$ and repeats the spectrum $2^{t_j}$ times.

Consequently for **any** sublist $I$ with $\sum_{j\in I}2^{t_j+r_j}\le 2^{cn}$, the triangle inequality off its Fourier support gives

$$
\sum_{j\notin I}|a_j|\,2^{r_j/2}\ \ge\ 2^{cn}.
$$

For polynomially many terms, take $I$ to contain all terms with $t_j+r_j\le cn/2$. At least one remaining term must have both $t_j+r_j>cn/2$ and $\log_2|a_j|+r_j/2\ge cn-O(\log n)$. This gives three constraints.

* High precision alone cannot make features of sublinear codimension and sublinear phase rank sufficient. Even unbounded coefficients fail there.
* With only affine phases, a polynomial list needs a flat of linear codimension with an exponentially large coefficient. In particular polynomial total absolute weight fails even with arbitrary overlap.
* With subexponential coefficient magnitudes a polynomial list needs a quadratic phase of linear rank on its effective support.

The spectral bound concerns the normalized Fourier coefficients of the grouped contributions. The displayed tradeoff uses the original, unnormalized list weights. The verifier uses quadratic sums, so expanding every frequency is unnecessary. An exponential coefficient can take polynomially many bits. Neither fact supplies a lower bound on unrestricted list length.

## 2. A construction that beats the parity count exactly

Consider binary edge bits with vertex demands of odd total parity. Replace each edge bit by the majority of three private bits. For each vertex forbid every raw local word whose decoded parity violates its demand. The [proof](parity_cost_proof.md#2-the-lift-to-products-of-affine-bits) gives an explicit product-of-affines encoding of those forbidden words using selector bits. This binary family satisfies the theorem above.

For a vertex $v$ let $h_v$ be its decoded failure bit. It is quadratic because majority of three is $ab\oplus ac\oplus bc$. Each edge occurs twice, so $\bigoplus_v h_v=1$ identically on **all** raw inputs. Fix a vertex order. Use

$$
\boxed{1=\sum_v h_v\,(-1)^{\bigoplus_{u<v} h_u}.}
$$

In ordinary integers the nonzero terms alternate $+1,-1,\ldots,+1$. For a bad local word the selector bits have odd parity by construction. Name the check for its first selected position. The conditions fixing the raw word, fixing earlier selectors to zero and requiring the named failure give disjoint affine pieces whose sum is $h_v$. Apply the prefix sign to each such piece. All coefficients are one.

The [compiler](parity_cost.py) outputs one term per check. The phases can be built with a running XOR. This is a polynomial construction for the given graph encoding, including writing the phases, and gives $U=0$ on every member with odd total charge. The code is given the graph. The lower bound concerns the visible equations even with knowledge of the graph. This example explains why a Fourier expansion cost cannot be used as the original term count.

## 3. Why that construction cannot be universal

More generally one can use any quadratic flags with total XOR one which each have short disjoint affine partitions naming failures. Ignoring the prefix signs then gives a representation of one **modulo two** by the same failure-supported flats. The [combined family](parity_cost_proof.md#6-imposing-the-earlier-precision-bound-at-the-same-time) requires exponentially many such pieces. This rules out the entire template, including arbitrary flag discovery and reordering, on that family.

On the combined family a polynomial list would simultaneously require:

1. A common denominator of at least $2^{\Omega(n)}$ for $U<1$. For an exact identity a factor of $2^{\Omega(n)}$ must divide the common denominator.
2. Exponential Fourier weight left over after the removal of exponentially many parity positions, with the accompanying codimension, rank and coefficient tradeoff of Section 1.

These conditions need not be carried by the same individual coefficient. Both are compatible with polynomial-bit rational arithmetic and direct quadratic sums. No conclusion about P versus NP follows. This gives a stopping rule for the approach. Disjoint local flags with running XOR signs, bounded Fourier lists, and small common denominators each fail universally even if discovery were free. The open case is the original unrestricted NO fit.

## Reproduction

Run `python -B -m sudoku.parity_cost_checks` from `research/bqp-cancellation-geometry`. The finite tests include both interpolation grids, signed averaging on a four-vertex graph, raw-bit and selector masks, ternary affine sections, and the exact binary construction. The original verifier gives $U=0$ on a 19-bit system. On the degree-three four-vertex graph the tests check the 9,216-term list directly at 512 assignments using the fact that a term fixes its local word. These checks do not establish the asymptotics. The frozen solver is unchanged.
