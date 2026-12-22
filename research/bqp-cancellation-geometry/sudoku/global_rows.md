# Can global row operations stay compact?

[Exact operator and total work](global_elimination.md) · [Earlier audit](factored_audit.md) · [Torus construction](factored_lower_bound.md)

**Research draft.** The preceding audit bounds inferences from a fixed number of affine clauses. Here we let a step read every earlier row and allow the rows to be sums of products. There is no bound on the number of parents in a **linear combination with the specified coefficients**. An arbitrary semantic implication from all the premises would be much stronger and is not covered.

This argument depends on the project's torus separation proof and needs independent review. The annihilating-polynomial technique has precedents in [Braun, section 9](https://arxiv.org/pdf/2609.23015#page=31) and [Alekseev et al., sections 1.2.1 and 4](https://eccc.weizmann.ac.il/report/2026/316/). The latter treats depth-three polynomial calculus over the binary field, among other proof systems. We apply that style of argument to the coordinates from our earlier audit. No priority claim is intended.

## 1. Rules and claim

Use functions of Boolean variables over $\mathbb F_2$. A term is any product of affine bit functions. It is the indicator of the flat where all its factors are one, allowing empty and full sets. A row is an XOR of terms and means that this function vanishes on solutions. The starting rows are $1+x+y+z$ and $xy$ for each exact-one triple. The target is $1=0$.

Allow a new row $R$ whenever the following identity holds on the whole Boolean cube, with any number of earlier rows $R_i$:

$$
R=\sum_i Q_i R_i.
$$

Here **each coefficient** $Q_i$ can itself be any XOR of terms. One may change the written expression using any identity on Boolean inputs. Identical terms can be shared throughout the proof. Let $S$ count the number of distinct product terms appearing in all written rows and coefficients, including initial and final rows. Neither distributing a product of sums in the rule nor checking an identity is charged in this lower bound. Ordinary Gaussian row operations, affine multiplication, monomial multiplication, and a direct certificate $1=\sum_j Q_j g_j$ are included. Invertible affine changes of variables can be substituted back on each term.

**Claim.** For the positive triples in [the earlier construction, section 6](factored_lower_bound.md#6-transfer-to-the-actual-exact-one-input), any such refutation needs $S=\exp(\Omega(m))$, on inputs of bit length $O(m^3\log m)$. The bound applies even to a single simultaneous step with all the input equations.

## 2. Proof

Apply the earlier affine substitution from the triple wires to the $v=236m^3$ binary coordinates. The substitution is defined on every assignment to those coordinates and preserves all pointwise identities. Products of affine forms remain products of affine forms, so the number of distinct terms cannot grow. Use the [map and independent image count from the audit](factored_audit.md#3-checking-exactly-what-the-torus-supplies). In detail, for $B\le m^2/36$ the map $P$ over $\mathbb F_4$ on Boolean functions through degree $B$ has the following properties.

* It kills the initial rows, which have degree at most two. It kills $qh$ when it kills $h$ and $\deg q+\deg h\le B$.
* For $k\le B$ with $Lk<v$, where $L=236\cdot9^3$, there is a space $U$ of functions of degree at most $k$ on which $P$ is injective, with

$$
\dim U\ge\frac{\prod_{j=0}^{k-1}(v-Lj)}{k!}.
$$

The map is used only to prove a lower bound. The calculation being bounded need not know the construction or the map.

Take $a=2L+4$, $k=\lfloor m^2/(36(1+2a))\rfloor$, $t=ak$ and $B=k+2t$. For sufficiently large $m$, $k\ge1$, $t\ge2$, $Lk<v$ and $t<v$. Classify each nonzero product term by the codimension of its support flat. A term of codimension at most $t$ reduces to a polynomial of degree at most $t$ by choosing independent defining equations. In **every** written row and coefficient discard terms of codimension greater than $t$, writing the results as $\bar R,\bar Q$. These truncated expressions need not give a sound proof by themselves.

Suppose

$$
S\binom{v-t-1+k}{k}<\dim U.
$$

Each discarded term is supported on a flat of dimension at most $v-t-1$. Restriction of $U$ to that flat has rank at most the binomial in this display. Indeed, substitute an affine parameterization and count monomials through degree $k$ in the free coordinates. The combined restriction map therefore has a nonzero kernel element $f\in U$. The **same** $f$ vanishes on every discarded support in the whole proof. Hence $fR=f\bar R$ and $fQ=f\bar Q$ for every written expression.

Induct on rows to show $P(fR)=0$. Initially use multiplication closure, since $k+2\le B$. At every later step we have the pointwise identity

$$
fR=\sum_i \bar Q_i(f\bar R_i).
$$

It holds because at points where $f$ is nonzero, all discarded terms vanish, and elsewhere both sides vanish. Each $f\bar R_i=fR_i$ has degree at most $k+t$ and zero image by induction. Its multiplier has degree at most $t$. Multiplication closure and linearity give the required zero image, **regardless of the number of summands**. After addition the degree is again at most $k+t$ since $fR=f\bar R$. This explains why neither depth nor the total number of parents uses up the degree allowance.

At the final row $R=1$ we get $P(f)=0$, contradicting injectivity. Comparing the lower and upper dimension bounds now yields

$$
S\ge
\frac{\prod_{j=0}^{k-1}(v-Lj)}{k!\binom{v-t-1+k}{k}}
\ge
\left(1+\frac{(a-1-L)k}{v}\right)^k
=\exp(\Omega(m)).
$$

The last estimate uses $k=\Theta(m^2)$ and $v=\Theta(m^3)$. This proves the claim subject to the audited map and independent image count.

## 3. Interpretation

A global linear combination can already be broken into binary additions. Counting all parents as one step makes the scope of the cost test explicit. The substantive extra freedom over parity clauses is storing whole XORs of factored terms and using similarly represented coefficients, including products of many affine tests. This is a restriction on representation, not a bound on every algebraic algorithm.

In particular, a product of sums with arbitrarily nested shared gates need not admit a short sum of products in this language. The polynomial-size expression $1+\prod_j(1+g_j)$ is the failure indicator of the whole system. It equals one everywhere exactly on impossible instances. A method granted free testing of that nested expression for identity with one would already have a decision oracle. No such oracle is used here. Mixed-field deductions, new nonlinear coordinates and algorithms that decide without producing these rows remain outside the claim.

[Checks](global_elimination_checks.py) exercise the weighted identity for multistep rows and coefficients. The [prior tests](factored_audit_checks.py) check the restriction dimensions and local character computations. These do not establish the asymptotic claim.
