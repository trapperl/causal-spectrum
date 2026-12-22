# How far can affine pieces compress a certificate?

[Unrestricted rational cancellation and the unique-solution promise](rational_transfer.md) · [Conversions](rational_transfer.py) · [Checks](rational_transfer_checks.py)

[Sign certificates](rank_bridge.md) · [Earlier binary argument](global_rows.md) · [Construction and proof](affine_precision_proof.md) · [Checks](affine_precision_checks.py)

**Research draft for independent review.** The disjoint affine partition used for the cycle example cannot work universally. Even allowing overlaps, arbitrary quadratic signs and small errors, there are inputs requiring exponentially many terms if the common denominator of the weights has sublinear bit length. Larger denominators can have polynomial bit length and the existing fitter can produce them. That distinction leaves the unrestricted question open.

## What is being bounded

For explicit binary failures $g_i$ that are products of affine bits, consider the [previous fit](rank_bridge.md#2-two-fits-in-place-of-full-moments)

$$
F(x)=\sum_{j=1}^{S} a_j g_{i_j}(x)\mathbf1_{A_j}(x)(-1)^{Q_j(x)},
\qquad R=1-F.
$$

Each $A_j$ is an arbitrary affine flat over the binary field and each $Q_j$ a binary quadratic of unrestricted rank. The coefficients are real unless specified. One successful upper certificate has $\sum_x R(x)^2<1$ in **unnormalized** units. Such a certificate establishes impossibility because $R=1$ at every solution. An exact certificate has $R=0$ everywhere.

The support of an individual term, ignoring its coefficient, is an affine flat contained in a named failure, since the failure fixes two affine bits to one. Drop zero terms. All results allow the best possible choice of features, with no charge for finding them.

## Main result

There are impossible systems on $n$ bits with $O(n)$ checks for which the following statements hold, for some absolute $c>0$ and all sufficiently large sizes in the family. They also hold for positive exact-one encodings with a possible change of constant. The scale $n$ counts bits of the assignment. The list of wires and checks can be written in $O(n\log n)$ bits.

| Allowed certificate | Necessary cost |
|---|---|
| Disjoint affine pieces naming failures | At least $2^{cn}$ pieces |
| Exact fit with rational weights of common denominator $D$ | Either $S\ge 2^{cn}$ or $2^{\lfloor cn\rfloor}$ divides $D$ |
| Fit with squared error below one and rational weights | Either $S\ge 2^{cn}$ or $D\ge 2^{cn}$ |
| Fit with squared error below one and arbitrary real weights | At least $2^{cn}$ distinct sets of active terms across the cube |

Here the common denominator may be the least common multiple of reduced denominators. The exact result concerns its **power of two**. In particular, allowing arbitrary odd denominators cannot rescue an exact fit. For approximate fits with different denominators, small individual denominators need not imply a small common denominator.

**Proof of the first three rows.** The [modular theorem](affine_precision_proof.md) gives $S\ge 2^{c_0 n}$ whenever the number $r$ of factors of two in $D$ is at most $c_0 n$ and the fit is exact off fewer than $2^{c_0 n}$ points. A disjoint partition gives an exact unit-weight fit. For the approximate result each nonzero residual has magnitude at least $1/D$, so fewer than $D^2$ points can have nonzero residual. Decrease $c$ to less than $c_0/2$.

**Proof of the last row.** At each point let $T(x)$ be the indices of the active supports. This set cannot be empty because that one point would contribute one to the squared error. Process the distinct realized sets $T$ by increasing size. If the current binary sum is zero on pattern $T$, add the indicator of the intersection of supports indexed by $T$, modulo two. It is one precisely on supersets of $T$, so previously processed patterns keep their values. The final sum is one everywhere. Each intersection is affine and lies in a named failure. The modular proof with modulus two applies directly. Thus at least $2^{cn}$ patterns were used. This argument needs only coverage. Enumerating patterns is avoidable in the Gram calculation.

For $S$ polynomial, if at most $w$ terms are simultaneously active there are at most $(S+1)^w$ patterns. Thus even with arbitrary real coefficients, maximal overlap must be $\Omega(n/\log n)$. A method that builds polynomially many disjoint cells, or explicitly lists every active pattern, fails on this family.

## Real weights drawn from a small list

A further restriction follows without assuming rational weights. If $S$ is polynomial, any successful fit on these systems must use $\Omega(n/\log n)$ distinct absolute coefficient values. This also holds if the coefficients are signed copies of a small list of real parameters.

**Proof.** Group equal absolute coefficients, absorbing their signs into the columns. Let there be $p$ groups. For each point $x$, let $h(x)$ be the integer vector of signed within-group counts, with entries bounded by $S$. Write $F(x)=h(x)\cdot a$. Let $M=(p+1)!(S+1)^{p+1}$. Discard points with $|1-F|\ge 1/(2M)$. There are fewer than $4M^2$ of them.

The remaining equations $h(x)\cdot b=1$ are exactly consistent. Otherwise there is a nonsingular minor of the augmented matrix using the last column and $q$ independent coefficient columns, where $q$ is the rank of the remaining coefficient matrix. Subtract the fitted vector from the last column, since it lies in the span of the selected columns. Expansion gives absolute determinant at most $(q+1)! S^q/(2M)<1$, impossible for a nonzero integer. By solving on independent rows and columns and zeroing free parameters we get rational coefficients with a common denominator at most $M$. If $\log_2 M$ is less than a sufficiently small constant times $n$, the modular theorem rules out this fit even with the discarded points. The claimed bound follows from $\log M=O((p+1)\log(S+1))$ for $1\le p\le S$.

## Transfer to the known unique solution

Apply the [selector construction](rank_bridge.md#3-a-universal-test-with-a-known-solution) to a hard impossible system. It adds one variable and linearly many checks. It produces a unique, explicitly known zero solution. A successful lower fit $L>0$ restricts at selector one to an upper certificate of squared error below one for the original system. The restriction cannot increase the term count, common denominator, distinct coefficient count or number of support patterns, retaining duplicates as separate terms. Thus the approximate bounds apply to precisely the promised constructor from the previous note. Even knowing the solution cannot guarantee a small disjoint partition.

## The denominator loophole is real

It would be incorrect to turn $D\ge 2^{cn}$ into an exponential **time** lower bound. Writing $2^n$ takes $n+1$ binary digits. Here is a direct test of the actual rational fitter. It demonstrates what a specified feature list can force. It makes no claim that the underlying two checks are hard.

Take $h$ a power of two. Use a selector $s$, an address ranging over $4h$ values, and $4h$ free padding bits. The failures are $1+s$ and $s$ over the binary field. On $s=1$ include the single feature $s$. On $s=0$ use the following features multiplied by $1+s$, all with phase zero. Unmentioned padding bits are free.

In layer $i=1,\ldots,h$ use four addresses with common layer prefix and suffixes $a=00,c=11$, and $b,d$ the other two suffixes in alternating order. Include these four features per layer.

* $z_i$ multiplies the indicator of $\{a_i,b_i,a_{i+1},d_{i+1}\}$, dropping the next layer at the end. This is affine because $a_i\oplus b_i=a_{i+1}\oplus d_{i+1}$.
* $p_i,q_i$ multiply the two lines $\{b_i,c_i\}$ and $\{c_i,a_i\}$.
* A slack coefficient multiplies the singleton $\{d_i\}$.

With $z_0=0$, the exact fit equations at $a_i,b_i,c_i$ are

$$
z_{i-1}+z_i+q_i=1,\quad z_i+p_i=1,\quad p_i+q_i=1.
$$

Thus $z_i=(1-z_{i-1})/2$. The slack coefficient is $1-z_{i-1}$. The unique exact fit has $z_i$ of reduced denominator $2^i$ by induction. The list has only $4h+1$ terms.

Even for squared error below one, each address residual has magnitude below $\epsilon=2^{-2h}$ by replication. Combining the three equations gives error below $3\epsilon$ in $2z_i+z_{i-1}=1$, so by induction the final coefficient differs from the exact value by less than $3\epsilon$. A distinct rational of denominator $D$ differs by at least $1/(D2^h)$. Hence $D>2^h/3$ for this list. Dropping the list restriction, the two failures themselves sum to one.

## Verdict for the proof strategy

The previous cycle construction relied on a disjoint partition. That route is closed in full generality. The stronger fitting method can exploit many overlapping supports and rational cancellation, and it checks the result without enumerating the support patterns. Our bounds leave that possibility open. The known-solution reduction still applies. No universal constructor, P versus NP separation or quantum simulation theorem follows.

Run `python -B -m sudoku.affine_precision_checks` in `research/bqp-cancellation-geometry`. The checks exercise the degree estimates, local character cancellation, 19,617 distinct gradient cosets through two separated centers on the four-dimensional cube, support-pattern interpolation and the forced-denominator example. For $h=32$ the unchanged fitter returns the predicted final denominator $4,294,967,296$ on a 129-term list over 136 bits. These finite checks do not establish the asymptotic estimates.
