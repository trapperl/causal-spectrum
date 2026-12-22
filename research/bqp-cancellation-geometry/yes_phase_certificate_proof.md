# Testing a universal YES certificate against the fair-coin subclass

**Outcome.** Signed combinations of polynomial total weight of bounded-degree Boolean phase checks on the original fair input bits cannot certify every promised YES circuit. One explicit sequence defeats **every fixed degree** as its size increases, even though its acceptance probability tends to one. The proof also permits the checks and real coefficients to be chosen with full knowledge of the gate list. It is a representation obstruction; giving the finder more search time cannot fix it.

The one-sided goal remains equivalent to deciding the promise: run a universally sound YES finder on a circuit and its output flip in alternation. Only the YES member can signal success, and it must do so in polynomial time. Here we test one proposed certificate format for such a finder, rather than add another fallback to the portfolio.

## Candidate and scope

Restrict to fresh zero wires, independent Hadamards preparing fair seed bits $x$, and a reversible classical suffix with output $f(x)$. Distinct seeds remain orthogonal, so $p=\mathbb E_U f$ under the uniform seed distribution $U$. This subclass already belongs to the project's original gate model. The [earlier coverage analysis](conserved_weight_proof.md) explains its connection to classical randomized computation.

A certificate proposes a real function
$$
h(x)=\sum_j c_j(-1)^{P_j(x)},\qquad W=\sum_j |c_j|,
$$
where $P_j$ is a Boolean polynomial over $\mathbb F_2$ of degree at most $d$. Constants are allowed, and $h$ can be negative. It must prove the **pointwise** inequality $h\le f$ and certify $\mathbb E_U h>1/3$. This is sound on promised instances. The question is whether such certificates with $W$ bounded by a polynomial in the input size always exist. We even grant free choices of the terms and a perfect verifier for both inequalities. The bound concerns total absolute weight, which differs from the bit length of the coefficients.

The proposal includes individual parity checks, quadratic-phase expectations of the kind already evaluated by the project, and signed sums of joint conditions. In fact an indicator of *any number* of simultaneous equations $P_i=e_i$ has a phase expansion of total weight at most one: multiply the factors $(1+(-1)^{P_i+e_i})/2$. Products of their signs add the exponents mod two, preserving the degree bound. This inclusion describes the lower bound's scope and does not require the implementation to expand the product.

## A single counterexample sequence

A block has $k$ rows and $m$ columns of independent seed bits, and computes
$$
g(x)=\bigoplus_{j=1}^m\prod_{i=1}^k x_{ij}.
$$
Use $r$ independent blocks. Reject precisely if **all** $r$ block bits are one; call that seed set $R$. In a column the AND is one with probability $2^{-k}$, so a block sign has mean $b=(1-2^{1-k})^m$. Independence gives
$$
p=1-\left(\frac{1-b}{2}\right)^r >1-2^{-r}.
$$
For $r\ge2$ these are promised YES circuits. The generator uses $kmr$ Hadamards and computes the products, XORs, and final complemented AND with clean workspace using native gates. The total gate count is $(2k-1)mr+r$. No exponentially large truth table is part of the input.

## Why low-degree checks cannot certify this YES

Fix a Boolean phase $\phi=(-1)^P$ of degree at most $k-1$ on a single block. Then
$$
\left|\mathbb E_U[\phi(-1)^g]\right|\le \delta,\qquad
\delta=b^{1/2^k}.
$$
Here is the correlation argument. Square the mean and apply Cauchy–Schwarz over all rows except row one. This bounds its square by the mean of the product with row one replaced by two independent copies. Repeat for every row, leaving previously doubled rows in the outside average. After $k$ squarings the right-hand side is the product over the $2^k$ choices of a row copy. In its exponent every monomial of $P$ cancels: a monomial of degree less than $k$ misses at least one row. The contribution from column $j$ of $g$ becomes the product of the $k$ row-copy differences in that column. These differences are independent fair bits, also independent across columns. The last product therefore has mean $b$, proving the bound. This uses a standard generalized-inner-product correlation technique; no new general correlation bound is claimed. [Viola and Wigderson, *Norms, XOR Lemmas, and Lower Bounds for Polynomials and Protocols*](https://theoryofcomputing.org/articles/v004a007/)

Condition on a block's rejecting value $g=1$. If $\mu=\mathbb E_U\phi$ and $c=\mathbb E_U[\phi(-1)^g]$, its conditional mean is $(\mu-c)/(1-b)$. Its change from $\mu$ is at most $(b+\delta)/(1-b)$. Now condition each of the $r$ blocks in turn. Fixing all other bits leaves the degree bound intact even for a phase that mixes variables from several blocks. The blocks remain independent at every step. Hence every allowed phase obeys
$$
|\mathbb E_{U\mid R}\phi-\mathbb E_U\phi|\le
\eta=\frac{r(b+\delta)}{1-b}.
$$
By linearity the change for $h$ is at most $W\eta$. But sound pointwise coverage forces $\mathbb E_{U\mid R} h\le0$, whereas a YES certificate needs $\mathbb E_U h>1/3$. It follows that
$$
W>\frac{1-b}{3r(b+\delta)}\ \ge\ \frac{1-b}{6r\delta}.
$$

Set $r=k\ge2$ and $m=16^k$. Then $\delta\le\exp(-2m/4^k)=\exp(-2\sqrt m)$. The gate list's encoded size is polynomial in $m$ and $k$; the required $W$ exceeds every polynomial in that size for sufficiently large $k$. At the same time $p>1-2^{-k}$. On this *one sequence*, all certificates in the candidate format with test degree at most $k-1$ obey the lower bound. In particular, any fixed degree eventually fails. Selecting the tests differently for each circuit, using signed coefficients, or insisting that the true YES probability be very high does not remove the obstruction.

**For linear parities even coefficient size can be left unrestricted in a sparse list.** Take $k=2$, $r=2$, and let $m$ grow. For a single block, writing the two rows as $a,b$, the uniform mean of $(-1)^{a\cdot b+u\cdot a+v\cdot b}$ is $2^{-m}(-1)^{u\cdot v}$ by summing over $b$ first. Every nonconstant parity therefore has absolute conditional bias $1/(2^m-1)$ on $g=1$. The two-block rejecting law is a product, so the same upper bound applies to every nonconstant seed parity. Write the combined, distinct parity coefficients of $h$ in its unique Fourier expansion, and put $\mu=\mathbb E_U h$. Since $h\le f\le1$, the function $1-h$ is nonnegative. Each nonconstant coefficient has magnitude at most $\mathbb E_U(1-h)=1-\mu$ by character orthogonality. If there are $T$ nonconstant parities, $\mathbb E_{U\mid R} h\le0$ implies $\mu\le T(1-\mu)/(2^m-1)$. Thus a successful certificate needs $T>(2^m-1)/2$, regardless of its coefficient budget. The stronger term-count statement here is for linear parities.

## Why this is a limitation of the proposed certificate

There is a short, sound certificate for these very circuits. If the **first** block bit is zero the circuit accepts, so $h_*(x)=(1+(-1)^{g_1(x)})/2$ is a pointwise lower bound. Its mean is $(1+b)/2>1/2$. Its phase has degree $k$, and its mean is efficiently computable from the disjoint column products with exact rational arithmetic. This can equivalently be read at the intermediate wire storing the block result. For this explicit layout, verifying the product structure from the listed gates and the certificate parameters takes polynomial time. The examples have easily certified YES answers.

Thus this result excludes a universal fixed-degree, polynomial-weight minorant **on the raw seed bits**. It leaves open gate-dependent intermediate coordinates, high-degree structured checks, other kinds of inequalities, and universal YES finding itself. It does not prove a separation between complexity classes or a failure of the project's full portfolio. In particular, proving the next individual degree works on a new panel cannot rescue the proposed fixed-degree universality claim.

## Reproduction

    OPENBLAS_NUM_THREADS=1 python yes_phase_certificate_checks.py

The script compares six generated native circuits with exact independent statevector simulation, checks 288 small low-degree correlations and conditional expectations in exact arithmetic, and enumerates every nonconstant linear parity in the small single-block bias checks. The all-degree conclusion comes from the proof. [Gate-list generator](yes_phase_certificate.py) · [Checks](yes_phase_certificate_checks.py)
