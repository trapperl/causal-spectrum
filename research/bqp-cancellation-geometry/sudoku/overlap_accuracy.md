# How accurately can failure parities correct overlaps?

[A common quadratic basis for unrestricted certificates](quadratic_basis.md) · [Conversion](quadratic_basis.py) · [Checks](quadratic_basis_checks.py)

[Unrestricted minimum](universal_terms.md) · [Earlier scalar interface](target_moments.md) · [Construction](overlap_accuracy.py) · [Checks](overlap_accuracy_checks.py)

**Research draft for independent review.** Inverse-polynomial error is universally achievable. The stronger $2^{-\sqrt n}$ mean squared error from the previous reduction needs superpolynomially many terms in a natural restricted model, even with arbitrary real weights chosen after seeing the entire input. The full verifier permits additional functions of the original variables. The proof below explains exactly where that distinction enters.

## 1. Two different expansions

Let $y=g(x)$ be the vector of $m$ failure bits on $n$ free binary inputs, $V=\sum_i y_i$ in integers, and $C$ an overlap correction. Its mean squared error is

$$
\epsilon=2^{-n}\sum_x (V(x)-1-C(x))^2.
$$

The original verifier allows terms $a g_i g_j\mathbf1_H(-1)^Q$ for distinct indices, arbitrary affine support $H$ and arbitrary binary quadratic $Q$ in $x$. The [previous proof](universal_terms.md#4-a-different-universal-formulation-for-the-unrestricted-minimum) shows that a polynomial-size list with $\epsilon\le 2^{-\sqrt n}$ on every impossible input would suffice to establish polynomial-size NO certificates by padding and restriction.

Here we first allow terms

$$
a\,y_i y_j\chi_S(y),\qquad \chi_S(y)=(-1)^{\sum_{l\in S} y_l}.
$$

These are legal because an XOR of the input failures is quadratic. Call their count $L$. This is a restriction on the **output expression**. The designer can inspect the equations, use unlimited search and choose input-dependent masks and coefficients. An arbitrary lookup table on $y$ is outside this short parity representation. In particular, a test that many failures all vanish can have a long expansion.

The [previous Fourier bound](parity_cost.md) counted parity functions of the raw variables $x$. A single parity of failures can already encode exponentially many of those, so that bound alone does not settle this model.

## 2. A universal construction and its price

For every integer $t\ge1$ and every list of checks we can deterministically construct $O(m^6t^2)$ pair terms giving absolute error at most $1/t$ **at every nonzero failure pattern**. In particular on impossible inputs $\epsilon\le t^{-2}$. If $m\le1$ the empty correction already works on nonzero patterns.

For $m\ge2$ take a power of two $q$ with $(m-1)^2t\le q<2(m-1)^2t$, using $q=2$ when the target is one. Use the finite-field powering construction of Alon, Goldreich, Håstad and Peralta, as presented in [Lovett's notes, Section 3, Theorem 3.1](https://cseweb.ucsd.edu/~slovett/teaching/WI17-CSE291/5-pseudorandomness.pdf#page=5). We use every binary linear functional on the field in place of a trace parameterization.

Number failures from zero. For $a\in\mathbb F_q$ and each binary linear functional $\ell$ on that field take the mask $S(a,\ell)=\{j:\ell(a^j)=1\}$. Let $D(y)$ be the mean of $\chi_S(y)$ over the $q^2$ choices. For fixed $a$, averaging over $\ell$ gives one if $\sum_j y_j a^j=0$ and zero otherwise. A nonzero polynomial of degree at most $m-1$ has at most $m-1$ roots. Hence $0\le D(y)\le(m-1)/q$ for all $y\ne0$.

Use $C=(V-1)(1-D)$. The error is $(V-1)D$, at most $(m-1)^2/q$ on nonzero patterns. To compile it into the actual format, telescope in increasing index order.

$$
1-\chi_S(y)=2\sum_{j\in S} y_j\chi_{S\cap\{0,\ldots,j-1\}}(y),\qquad
(V-1)y_j=\sum_{i\ne j} y_i y_j.
$$

This takes at most $m(m-1)q^2$ terms with rational weights before merging repeated prefixes. The code uses all $2^m$ masks when cheaper, yielding zero error on nonzero patterns. It takes polynomial work in $n,m,t$ including construction of a field by trial division in binary polynomial arithmetic. A nonzero error is allowed here. At a solution every pair term vanishes and the squared error is one. **A small mean alone cannot certify impossibility.** The strict test is on the sum, or on a smaller instance recovered from a padded system.

For any fixed inverse-polynomial target the construction is polynomial. Taking $t=\lceil 2^{\sqrt n/2}\rceil$ gives a universal $O(m^6 2^{\sqrt n})$ upper bound for the relaxed target. Padding to $(n+1)^2$ turns that dependence back into an exponential in $n$.

## 3. Lower bound for arbitrary choices of failure parities

**Theorem.** For each $k\ge1$ there is an impossible product system with $n=3k-1$ and $m=3k$ such that any $L$-term correction of Section 1 satisfies

$$
\boxed{\epsilon+2^{-k}\ \ge\ \big[2(1+m+4L)\big]^{-14}.}
$$

For $\epsilon\le2^{-\sqrt n}$ this implies $L=2^{\Omega(\sqrt n)}$. For any larger dimension between successive members add at most two unused bits. This leaves the failure distribution unchanged. Together with Section 2 the worst-case cost for $m\le n+1$ is $2^{\Theta(\sqrt n)}$ in the restricted model. More generally, for polynomially many checks a polynomial list can guarantee any fixed inverse-polynomial error, but cannot guarantee an error smaller than every inverse polynomial. The constants in the exponent are not optimized. The argument uses no computational hardness assumption.

### The analytic estimate

Let $P$ be a sum of at most $s\ge1$ parity functions of any number of bits with arbitrary real or complex coefficients. Give the bits independent probabilities $\Pr[1]=3/4$. Then

$$
\|P\|_\infty^2\le (2s)^{14}\,\mathbb E|P|^2. \tag{1}
$$

To prove it, merge identical frequencies $v_i$ and exclude the trivial zero sum. Scale the coefficients $c_i$ so $\sum_i|c_i|^2=1$. Put $d_{ij}=|v_i\oplus v_j|$ for Hamming distance and

$$
h(z)=\sum_{i,j}\overline{c_i}c_j(-z)^{d_{ij}}.
$$

The sum of absolute values of its polynomial coefficients is at most $s$ by Cauchy–Schwarz. We have $h(0)=1$ and $h(1/2)=\mathbb E|P|^2$.

**Comparison.** For $1/2\le z\le3/4$, take independent bits with sign mean $-z$. Independently reveal each frequency coordinate with probability $1-1/(2z)$, grouping indices with equal revealed coordinates. Two indices stay together with probability $(1/(2z))^{d_{ij}}$. For each grouping, the squared absolute value of the full sum is at most $s$ times the sum of squared absolute values of the group sums. Average over bits and grouping. The left side becomes $h(z)$ and the right side becomes $s h(1/2)$. Thus $0\le h(z)\le s h(1/2)$ on the entire interval.

**Interpolation.** Set $d=\lceil\log_{4/3}(2s)\rceil$ and take $d$ equally spaced nodes $t_i$ including the endpoints of $[1/2,3/4]$. Define

$$
B(z)=\prod_i\frac{t_i-z}{1-t_i z},\qquad
1-B(0)B(z)=\sum_i\frac{\lambda_i}{1-t_i z}.
$$

The partial fractions exist since the left side vanishes at infinity and the poles are simple. On the unit circle $|B|=1$, and there are no poles on or inside it. Each Taylor coefficient of $B$ therefore has absolute value at most one by Cauchy's coefficient formula. Comparing coefficients for every integer $j\ge0$ gives

$$
\left|\mathbf1[j=0]-\sum_i\lambda_i t_i^j\right|\le B(0)\le(3/4)^d.
$$

For the weights multiply by $1-t_i z$ and set $z=1/t_i$. This gives

$$
|\lambda_i|=\frac{B(0)}{t_i}(1-t_i^2)
 \prod_{l\ne i}\frac{1-t_l t_i}{|t_i-t_l|}
\le\prod_{l\ne i}|t_i-t_l|^{-1}.
$$

The spacing $1/(4(d-1))$ gives $\sum|\lambda_i|\le [8(d-1)]^{d-1}/(d-1)!\le(8e)^{d-1}\le(2s)^{12}$. The last step uses $8e<(4/3)^{12}$. Applying the monomial estimate to $h$ yields

$$
1\le s(3/4)^d+(2s)^{12}s\,h(1/2)
\le \tfrac12+(2s)^{12}s\,h(1/2).
$$

Hence $h(1/2)\ge(2s)^{-13}$. The normalized sum has $\|P\|_\infty^2\le s$, giving (1) after undoing the scaling. The proof is independent of coefficient size and frequency degree.

### Applying the estimate to actual impossible inputs

Reuse the first three outputs of the project's [earlier query construction](target_moments.md#construction). Start with independent fair triples $(u_i,z_i,w_i)$ and condition on $\bigoplus_i u_i=1$. Eliminate $u_1$ to obtain the stated number of free bits. In each block the checks are

$$
(1+z_i)u_i,\qquad z_i w_i,\qquad z_i(1+w_i).
$$

All vanish only when $z_i=u_i=0$, impossible simultaneously. This is an explicit system, with no hidden data withheld from the designer.

Write $R=V-1-C$. As a formal function of failures, $R(0)=-1$ and it has at most $s=1+m+4L$ parity frequencies by $y_i=(1-\chi_{\{i\}})/2$. Fix $w$ arbitrarily. Before conditioning, sample each pair $(u_i,z_i)$ by choosing one of the three nonzero two-bit vectors $a_i$ uniformly, then setting the pair to $b_i a_i$ with independent $\Pr[b_i=1]=3/4$. This is exactly uniform on the four pairs.

Fix all $a_i$. Each output in block $i$ is either zero or $b_i$. The restriction of $R$ is still a sum of at most $s$ parities in $b$, with value $-1$ at the origin. Let $M$ be its squared maximum, so $M\ge1$. If $p_a$ is the conditional probability that every $z_i=0$ under these fixed directions, (1) gives

$$
\mathbb E_b[|R|^2\mathbf1[\exists i:z_i=1]]
\ \ge\ M((2s)^{-14}-p_a)\ \ge\ (2s)^{-14}-p_a .
$$

In the last step use nonnegativity of the left side if the bracket is negative. Average over the directions and $w$. The average of $p_a$ is $2^{-k}$. Finally any $z_i=1$ leaves $u_i$ completely unobserved by the checks, so the odd parity condition does not change the expectation on this event. Dropping the remaining nonnegative contribution proves the theorem.

## 4. How much extra raw data defeats the argument?

There is a quantitative extension. Permit each summand to be multiplied by an arbitrary function of the $w$ bits and the raw $(u_i,z_i)$ of at most $d$ specified blocks, possibly different per term. These are the original block labels **before** eliminating the parity equation. An arbitrary function of $u_1$ counts as reading that one labeled bit even though its free-coordinate expression is long. A parity of many independent $u_i$ counts all the labels it uses. We require an expression of this form whose values agree on the odd slice. Off the slice use that same expression.

With $s=1+m+4L\,2^d$ the argument now gives

$$
\epsilon+2^{-k}\sum_{j=0}^{\min(2d,k)}\binom{k}{j}\ge(2s)^{-14}.
$$

Indeed for fixed $w,a$ the extra function on a line has at most $2^d$ Fourier coefficients. At the origin each correction still vanishes. Restrict the expectation to more than $2d$ nonzero $z_i$. In the expansion of $|R|^2$, each cross term can inspect at most $2d$ hidden $u_i$ beyond the failure bits. At least one independent fair $u_i$ remains unobserved in that cross term, which suffices for the same conditional expectation **term by term**. The binomial sum is the probability removed. For polynomial $L$ and $d=o(\sqrt k)$ the right side is $2^{-o(\sqrt k)}$, while the removed probability is $2^{-k+o(k)}$. Thus this extension still misses the target.

**Why the unrestricted minimum remains open.** On these same inputs use the running sign $(-1)^{u_1\oplus\cdots\oplus u_{i-1}}$ in block $i$. Keep the first failure as it is and restrict the second and third to the affine condition $u_i=1$. These three supported failures sum to $u_i$. Their signed sum across all blocks is exactly one, by odd parity. This gives $3k$ terms in the original NO format. Multiplication by $V-1$ gives an exact pair correction of at most $3k(m-1)$ terms. It can use long parities of raw inputs. The proof above therefore cannot exclude polynomial lists in the full model.

This resolves a proposed universal accuracy mechanism. Merely improving the selection or weighting of parity masks of the failures cannot succeed. The unrestricted problem includes global functions of the original input variables. No separation of complexity classes follows.

## 5. Reproduction

Run `python -B -m sudoku.overlap_accuracy_checks` from `research/bqp-cancellation-geometry`. The checks cover the finite-field mask counts, both construction paths, the exact distribution after conditioning, the raw-variable fits, the partial-fraction weights and the biased Gram comparison. These are finite tests of the implementation and identities. They do not establish the asymptotic lower bound, which needs independent review.
