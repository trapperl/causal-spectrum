# A signed average for impossibility certificates

[Statement and implications](parity_cost.md) · [Earlier local laws](combined_construction.md) · [Earlier modular proof](affine_precision_proof.md)

**Claim.** For arbitrarily large $n$ there are impossible systems of $O(n)$ products of affine bits for which the Fourier tail bound in [Section 1](parity_cost.md#1-the-test-and-the-new-bound) holds. The first construction has a linear number of quadratic signed terms giving an exact certificate. A second construction also obeys the old modular lower bound. This is an internal proof draft.

## 1. A bounded-degree network

Let $q=2$ or $3$. Use a connected simple graph with $N$ vertices, maximum degree $\Delta$ fixed, minimum degree at least three and edge expansion $\alpha>0$. Every set of at most $N/2$ vertices has boundary size at least $\alpha$ times its size. Write $m$ for its number of edges and $M$ for oriented incidence over $\mathbb F_q$. Choose a demand vector $b$ of sum one. No edge assignment $y$ satisfies $My=b$.

For $q=3$ take the [graphs already constructed](affine_precision_proof.md#2-a-graph-with-two-deletion-properties). For $q=2$ we may make them cubic by replacing each vertex of degree $d$ by a $d$-cycle, attaching its incident edges to distinct cycle positions. For a set of size $s$ at most half the new graph, let $p$ cycles be partial. The boundary $B$ is at least $2p$. Each of the counts of full and empty cycles is at least $s/64-p$. If the full cycles are the smaller group, apply the original expansion to them, otherwise apply it to the empty cycles. Discount at most $64p$ edges touching partial cycles. Thus $B\ge 2s/64-66p$ and $B\ge s/1088$. Hereafter $N,m$ refer to the graph actually used.

We first specify a bounded alphabet of **formal bits** and a list of legal bit tuples at each vertex. Formal bits are shared between at most two adjacent vertices. Each bit has a designated owner among them. The following properties suffice.

* Every edge assignment $y$, including assignments with defects, defines a formal bit word $x(y)$ injectively. Each bit is a function of the trits or bits incident to its owner.
* The formal bits read at $v$, when evaluated on edges, depend only on the star at $v$. If that star satisfies its demand, the tuple is legal.
* No formal bit word is legal everywhere. Each star uses a bounded number of distinct bits, at least two.

For the binary case use edge bits themselves and the permitted parity at each star. The ternary choice is described in Section 6.

## 2. The lift to products of affine bits

Replace each formal bit by three raw bits whose majority decodes it. At every vertex forbid each raw local word $\tau$ whose decoded tuple is illegal. The number of local words is bounded independently of $N$. For a forbidden word on $l$ positions with local raw variables $u_j$ take $l-1$ private selector bits and set the last selector to one XOR their sum. Write the full list as $z_1,\ldots,z_l$. The failures for this word are

$$
g_{\tau,j}=z_j(1\oplus u_j\oplus\tau_j),\qquad 1\le j\le l.
$$

If the raw word equals $\tau$, an odd number of selectors are on and some check fails. Otherwise selecting one differing position satisfies all these checks. The lift is impossible, with $n=\Theta(N)$ input bits and $O(N)$ checks. Constants may be very large. The selector construction is used to avoid exposing a decoded bit as an individual linear coordinate.

## 3. A low-norm signed average on edges

We need a linear functional $\Lambda$ on functions of the edge assignment, with $\Lambda(1)=1$. Choose a small constant $\delta>0$ later, put $W=\lfloor\delta N\rfloor$, and let

$$
D=\Delta(W+2),\quad d=1+\lceil D/\alpha\rceil,\qquad A=\lceil 4q d^2/N\rceil.
$$

Take $\delta$ small enough that $D<\alpha N/2$ and $qd<N/2$ for large $N$. For $j=1,\ldots,d$ put

$$
k_j=q(j+\lfloor j^2/A\rfloor)-(q-1),\qquad
\lambda_j=\prod_{i\ne j}\frac{k_i}{k_i-k_j}.
$$

The nodes increase, begin at one and are at most $N$, since $q d^2/A\le N/4$. They are all one modulo $q$. The weighted sum of values at these nodes evaluates every polynomial of degree below $d$ at zero by Lagrange interpolation.

For node $k$ choose a uniform set $T$ of $k$ vertices and then a uniform solution to $My=b-\mathbf1_T$. The right side sums to zero in $\mathbb F_q$, so there are $q^{m-N+1}$ solutions by spanning tree elimination. Let $\Lambda$ be the sum of these expectations with weights $\lambda_j$. Its total variation is at most $L=\sum_j|\lambda_j|$. Its norm as a linear functional for **unnormalized** Euclidean length is at most $Lq^{-(m-N+1)/2}$, by the triangle inequality for the individual uniform distributions.

**Cost of interpolation.** We have $|k_i-k_j|\ge q|i^2-j^2|/A$ because the linear spacing absorbs the rounding, and $k_i\le qi(i+A)/A$. Consequently

$$
|\lambda_j|\le
\prod_{i\ne j}\frac{i^2}{|i^2-j^2|}
\prod_{i=1}^d(1+A/i)
\le 2\binom{d+A}{A}.
$$

The first product equals $2(d!)^2/((d-j)!(d+j)!)$. Hence $\log L\le \log(2d)+A\log(e(d+A)/A)$. For fixed graph constants and sufficiently small fixed $\delta$, the limiting upper bound on $\log L/N$ is $O(\delta^2\log(1/\delta))$. In particular it can be made arbitrarily small compared with $\delta$.

**Local vanishing.** If a function $h$ depends on at most $\Delta(W+1)$ edges and vanishes whenever the demand at a specified vertex $v$ holds, then $\Lambda(h)=0$. Here is a proof that allows the edges to be scattered.

Expand in characters $\chi_f(y)=\exp(2\pi i f\cdot y/q)$ supported on the chosen edges. At every node a nongradient character averages to zero by translation along the kernel of $M$. For $f=M^\top p$ supported on at most $D$ edges, remove those edges. A majority component remains, since otherwise summing component boundaries gives $\alpha N\le2D$. Normalize $p$ to zero there. Its support has size at most $D/\alpha$ by expansion of the complement. The expectation at node $k$ is

$$
\exp(2\pi i p\cdot b/q)\ \mathbb E_{|T|=k}
\prod_{u\in\mathrm{supp}(p)}
[1+(\exp(-2\pi i p_u/q)-1)\mathbf1_{u\in T}].
$$

It is polynomial in $k$ of degree below $d$, since a specified $a$-subset is contained with probability $\binom{k}{a}/\binom{N}{a}$. Interpolation therefore leaves exactly the prefactor. For a character of $h$, multiplication by $\chi_{M^\top e_v}$ keeps both labels within $D$. If the original label is a gradient, normalize using the majority component after deleting the union of the old edges and the star. It is contained in both earlier majority components, and $v$ is isolated. The new potential is then $p+e_v$. Nongradients stay nongradients. Thus $\Lambda(h\chi_{M^\top e_v})=\exp(2\pi i b_v/q)\Lambda(h)$. On the other hand, under every sampled assignment $h$ can be nonzero only at a defect of $v$, where $(My)_v=b_v-1$. The two multipliers differ, so $\Lambda(h)=0$.

## 4. Random choices which erase a specified parity

The next procedure has two stages. Pick an outer random seed $\rho$ once. For each $y$ define a distribution of lifted words using independent inner fair coins. Write $P_\rho f(y)$ for its conditional average of $f$.

1. For each formal bit and each of its two possible values, the seed samples two independent triples **with replacement** from the four raw words of that majority. For the actual value, the inner coin chooses between its two samples.
2. For each forbidden word, the seed proposes a uniform pair of distinct selector positions. When both positions differ from the current raw word's corresponding entries in $\tau$, an independent inner coin chooses one of them. Otherwise choose the first mismatch, or position one if none exists. Set exactly that selector to one. The final implicit selector agrees with this rule.

The outer samples for distinct bits and proposals are independent. This distribution satisfies every check belonging to a legal star. Each lifted word in the distribution determines $y$ by decoding and injectivity. Thus Jensen's inequality gives

$$
\sum_y |P_\rho R(y)|^2\le\sum_x |R(x)|^2
$$

for every fixed seed, where $x$ now ranges over lifted words. In particular $|\Lambda P_\rho R|\le Lq^{-(m-N+1)/2}$ when $U<1$.

Fix a parity $\chi_s(x)=(-1)^{s\cdot x}$ on these lifted words and a named check $g_i$ at vertex $v$. A selector character has coefficient zero on the implicit last position. Mark each star where some selector list has nonconstant coefficients. Let $a$ be the number of marked stars. Count also the $b'$ formal bits with a nonzero raw parity mask outside all marked stars' lists of bits. Put $w=a+b'$.

* If $w\le W$, then $P_\rho(g_i\chi_s)$ depends on the edges of at most $w+1$ stars, allowing the owners of the remaining raw bits. It vanishes whenever $v$ is legal, so Section 3 gives $\Lambda P_\rho(g_i\chi_s)=0$ for every seed.
* If $w>W$ and $a\ge w/2$, choose nonadjacent marked vertices excluding $v$ by greedy selection. There are at least $(a-1)/(\Delta+1)$. At each, choose an active selector list. Some pair of different coefficient values lies in different raw triples, since all cross-triple pairs form a connected graph. With probability at least $1/\binom{l}{2}$ this pair is proposed. For each of its two raw positions demand that all four outer samples, two per possible majority, disagree with the corresponding bit of $\tau$. Each prescribed position has either value with probability at least $1/4$ even given the majority. The combined event has probability at least $4^{-8}/\binom{l}{2}$. It forces a fair choice flipping the character sign, leaving $g_i$ and all other lists unchanged for every $y$. Hence $P_\rho(g_i\chi_s)$ is identically zero. The events at the selected vertices are independent.
* Otherwise $b'>w/2$. Drop bits in the named star, costing a bounded number. Each other counted bit has a nonconstant parity on either majority fiber because each fiber consists of four affinely independent points. Both pairs of outer samples have opposite signs with probability at least $(3/8)^2$. This event annihilates the conditional average for every $y$. No relevant selector list reads that triple. These events are independent across the counted bits.

Consequently for a fixed position $(i,s)$ the probability that $\Lambda P_\rho(g_i\chi_s)$ is nonzero is at most $p=\exp(-c_1 W)$ for a graph-dependent constant $c_1>0$ and all large $N$. Its absolute value is always at most $L$. Crucially the collision that cancels the average works for all edge inputs simultaneously.

## 5. Keeping arbitrary coefficients on exceptional positions

Choose $\delta$ small enough that $\log L<c_1W/4$ for large $N$ and $Lq^{-(m-N+1)/2}<1/2$. The latter is possible since $m\ge3N/2$. Let $J$ be any set of at most $\exp(c_1W/2)$ Fourier positions. With probability at least $1-|J|p\ge1/2$ the functional kills every $g_i\chi_s$ on this list. Call this event good.

For $F_i=g_i F_i$ and $R=1-\sum_iF_i$ with $U<1$, every good seed satisfies

$$
\tfrac12\le\left|\Lambda P_\rho(1-R)\right|
\le \sum_{(i,s)\notin J}|b_{i,s}|\ |\Lambda P_\rho(g_i\chi_s)|.
$$

Multiply by the good-event indicator and average without conditioning. The right side is at most $Lp$ times the remaining coefficient mass. Hence that mass is at least $1/(4Lp)$. Since $n=\Theta(N)$, both exponential rates in the statement follow after reducing the constant. This argument does not bound the individual coefficients or require an exact identity.

## 6. Imposing the earlier precision bound at the same time

For $q=3$ use the formal bits of [Section 3 of the modular proof](affine_precision_proof.md#3-binary-coordinates-for-a-ternary-contradiction). At each star of degree $d_v$ there are $3^{d_v-1}-1$ local trace bits, with the two single-edge bits shared across each edge. The legal tuples are the trace evaluations of the $3^{d_v-1}$ legal trit words. They form an affine basis of the local binary cube in the sense that appending a constant column gives a square invertible binary matrix. This follows from the character basis and the invertible trace pair transformation in that section. The two shared bits identify a trit injectively. A word legal at every star would give a consistent flow, and the three hypotheses of Section 1 hold. The lift has enormous fixed local size. No efficient practical benchmarking of that size is claimed.

To transfer the modular bound, embed the original formal cube affinely into the lifted one. Send each bit $x$ to $(x,0,1)$, whose majority is $x$. On each legal local tuple choose any mismatch for each forbidden raw word and set its selector list one-hot. Extend these choices **as affine functions of the local formal bits** using the invertible table. The implicit selector is correct identically because the affine sum equals one on the whole affine basis. No Boolean multiplication is used to define the extension. This is injective because the first raw bits recover the original formal word.

After restriction to that section each failure is a product of two affine bits local to a star and vanishing on legal stars. Each affine support restricts to an affine support or the empty set, and each quadratic phase remains quadratic. Injectivity cannot increase either the exceptional-point count or total squared error. The proof of [the modular estimate](affine_precision_proof.md#6-an-integer-multiplier-that-removes-the-expensive-terms) needs exactly these local vanishing and representation properties. It therefore applies in the original formal dimension, which is still a constant fraction of the lifted dimension. In particular the denominator and modulo-two conclusions in [the main note](parity_cost.md) hold simultaneously with the Fourier bound on this same family.
