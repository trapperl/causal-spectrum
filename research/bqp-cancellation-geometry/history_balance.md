# How much cancellation does amplification require?

[Previous control theorem](quartic_controls.md) · [Compiler](history_balance.py) · [Tests and generators](history_balance_checks.py) · [Run log](history_balance_checks.log)

[Next · Can a wrong history be exposed efficiently?](history_separation.md)

**Result.** For every circuit in the project's real gate set, the path sum obeys the same normalization bound after **any linear sign change** on its doubled history variables. This gives an exact sum-of-squares law for every partition by parities. It also gives a way to certify small influence without bounding the amplification exponent. When the reduced phase separates, compare each evaluated piece with its largest possible response to a linear sign change. The product of these ratios bounds the whole sign, even with the other pieces left unevaluated.

The law is universal. Finding a useful separation or another inexpensive evaluation remains conditional. Section 6 shows why small individual contributions, even with tiny total squared mass, do not settle a promised decision.

## 1. Identify the multiplier from the gates

Use H, X, CX and CCX on zero input. The observable is $Z_o$, with sign $s=1-2p$. After exact cancellations and removal of irrelevant gates, replace each controlled flip by H on the target, a diagonal Z, CZ or CCZ and H on the target. Cancel again. This is the project's [phase expansion](bqp_experiment_v5.py), with the final labels left free.

Record a fresh bit for each H output. A Hadamard contributes $(-1)^{ab}/\sqrt 2$ between its incoming bit $a$ and outgoing bit $b$. Diagonal gates contribute monomials of degree at most three. Thus the path phase $F$ is cubic or lower. Of the $h$ fresh bits, let $z$ be the last ones on their respective wires, and $x$ the $d$ earlier, internal bits. Unchanged wires remain zero. Write $y=(x,z)$. The amplitude at $z$ is

$$
2^{-h/2}\sum_x(-1)^{F(x,z)}.
$$

Pair two paths ending at the same $z$, writing the second internal label as $x+u$. Define

$$
P(y,u)=F(x,z)+F(x+u,z)+z_o,
\qquad c_u=\mathbb E_y(-1)^{P(y,u)}.
$$

Use $z_o=0$ if the output wire never had an H. All polynomial arithmetic is over the binary field. Then

$$
s=\sum_{u}c_u=2^d\mathbb E_{y,u}(-1)^{P(y,u)}.
$$

The factor $2^d$ comes from replacing a sum over internal differences by an average. For a **fixed** difference $u$, the derivative is at most quadratic. One $c_u$ is therefore computable in polynomial time. There can be exponentially many.

## 2. A conservation law for arbitrary parities

For every linear form $L(y,u)$ let

$$
S_L=2^d\mathbb E_{y,u}(-1)^{P(y,u)+L(y,u)}.
$$

**Uniform bound.** $|S_L|\le1$ for all $L$. Indeed, $L=\alpha\cdot x+\beta\cdot z+\gamma\cdot u$ can be written as

$$
(\alpha+\gamma)\cdot x+\beta\cdot z+\gamma\cdot(x+u).
$$

Apply the first two terms on the first circuit and the last term on the second. A sign on a path bit is implemented by Z immediately after its H. Both modified circuits are unitary. The twisted sum is the overlap of their unit output states with $Z_o$ inserted between them. Cauchy-Schwarz proves the bound. This argument uses the path origin of the polynomial. An arbitrary scaled cubic need not satisfy it.

**Partition identity.** For any $k$ independent binary parities collected in $B$, let $C_a$ be the contribution to $s$ from assignments with $B(y,u)=a$. These are weighted contributions, so their sum is $s$. Fourier inversion on $k$ bits gives

$$
C_a=2^{-k}\sum_t(-1)^{t\cdot a} S_{tB},
\qquad
\boxed{\sum_a C_a^2+2^{-k}\sum_t(1-S_{tB}^2)=1.}
$$

To check the square identity, expand and sum over $a$. Unequal frequencies cancel. Every term in the second sum is nonnegative. In particular every individual affine cell has magnitude at most one. If a completed cell has magnitude one, the sum on every other parallel cell is zero, so the original sign is known. This works even if the actual search tree used different cuts on other branches. The compiler stops at such a cell.

For $B=u$, the two circuits receive identical inserted signs. If $p_t$ denotes the resulting output probability, the identity becomes

$$
\sum_u c_u^2+4\mathbb E_t p_t(1-p_t)=1.
$$

A small sum of squares alone cannot bound a sum over exponentially many shifts.

**A necessary rank condition.** On a codimension-$k$ affine slice the contribution is $2^{d-k}$ times its uniform signed mean. Every linear twist of its free coordinates extends to a linear twist of the full coordinates up to a constant. Applying the same partition argument after that twist bounds the magnitude by one. If the restricted phase is quadratic of polar rank $r$, some linear twist has absolute bias $2^{-r/2}$. Pair off $r/2$ binary quadratic blocks and cancel the residual linear part with a twist. Hence

$$
\boxed{k+r/2\ge d.}
$$

This is a lower bound on how much cancellation an amplified calculation must retain once a slice is quadratic. It holds even if its actual untwisted sign vanishes.

## 3. Use the bound without knowing the other factors

Suppose exact reductions leave $2^e\mathbb E(-1)^Q$ with the uniform bound for every linear twist. The reductions used here preserve that property.

* Restricting to one affine cell and retaining its actual weight uses section 2. If the other cells were proved zero for the original sign, that cell alone gives the original sign. They need not remain zero under twists.
* Eliminating a free bit or an affine derivative by the [pairing rule](block_compiler.md) preserves the bound. In coordinates adapted to that direction the phase has form $aL(w)+R(w)$ with affine $L$. Averaging over $a$ imposes $L=0$. Every linear twist on the surviving coordinates extends to one independent of $a$, so exactly the same elimination and scale adjustment hold. The zero and constant cases are immediate.

Now write $Q=c+\sum_i Q_i$ on disjoint sets of live variables. Let $b_i=\mathbb E(-1)^{Q_i}$ and $M_i=\max_\ell |\mathbb E(-1)^{Q_i+\ell}|$, with $\ell$ linear on that component. Each $M_i>0$ by Fourier inversion. The maximizers can be used together. Therefore

$$
2^e\prod_i M_i\le1,\qquad
\boxed{|s|\le\prod_{i\in I}\frac{|b_i|}{M_i}}
$$

for **any** subset $I$ of components when the reduction represents the full sign. The analogous inequality holds for the contribution of a single cell. This eliminates $e$ from the upper bound. A lower bound on $M_i$ from a tested twist also works if positive, using the better of it and $|b_i|$.

The implementation computes exact maxima for small components by a Walsh transform. It uses this bound at the root after pruning and joint pairing. The exact counts of the remaining components can be skipped. If the components share variables, the product argument fails. Even with disjoint pieces, all ratios can equal one.

## 4. How the compiler finds groups

On a current affine set of shifts, write the polar matrix in $y$ of the conditional quadratic as $A_0+\sum_i u_i A_i$ in free shift coordinates. These entries are affine since $P$ is cubic. Find the common kernel of all these matrices by binary elimination. For each basis vector $v$ of the kernel, $D_v^y P$ is independent of $y$. If it equals one, pairing $y$ with $y+v$ cancels the entire coefficient.

**Why the required equation is affine in the shifts.** In original coordinates let $G=D_v F$, a quadratic. Then $D_v^y P$ is $D_u G$ plus the constant output change. On the cell its linear part in $y$ vanishes. Thus the original shifts in the cell belong to the radical of the polar form of $G$. The function $G(u)+G(0)$ is linear on that radical, hence affine on the parameterized cell. The code verifies the degree, imposes all zero conditions and repeats until stable. A fixed shift removes a summation index, with no averaging factor.

Let $m$ free shifts remain and let $k$ now denote the rank of the map from them to polar-matrix variations. If $k=0$, every remaining shift has the same polar matrix and survived all radical tests. Each coefficient has magnitude $2^{-r/2}$ at fiber rank $r$. Thus $2^{m-r}\le1$ by section 2. Also the **joint** phase on the free shifts and paths is quadratic. Indeed all variation directions are in the radical of the third difference of $F$, so every cubic term involving one of those directions vanishes. The pure path cubic already cancels. One quadratic sum therefore evaluates the whole group. Its joint polar rank is at least $2m$ by the rank condition. The code checks both rank inequalities.

If $k>0$, the compiler first tries joint affine elimination, separation of disjoint monomial components, and the [parity search](parity_sets.md) within each. If that trial fails, it returns to the original cell and splits a nonconstant entry of the polar matrix. This reduces $k$ by at least one on both children. At most $2^{k+1}-1$ cells are needed from the first pruned root without caps. Affine elimination, structural searches at fixed depth, rejected trials and quadratic sums cost polynomial work per cell. The number of bits of every count is polynomial. Thus a logarithmic bound on the initial variation rank suffices for polynomial time, even for linear $d$. Joint reductions can finish much earlier.

The optional component transform at width $w$ costs $2^w\mathrm{poly}(h)$ per tested component. The optional outer pass conditions at most $b$ wires whose first operation is H and which are never targeted again. They are fair independent labels in the final computational measurement because the labels remain distinguishable. It simplifies each classical branch, pools identical gate lists and averages certified intervals, with $[0,1]$ on an unresolved branch. This costs at most $2^b$ passes. Both options have polynomial overhead at logarithmic widths.

## 5. A decision with growing amplification

The [gate generator](history_balance_checks.py) builds independent blocks. In each, prepare fair $g,h,c$ and compute $a=gc$, $b=h(1+c)$. XOR $ab$ into the common output. The two factors are mutually exclusive. Their direct meaning verifies the answer independently of the compiler.

In the history representation the output shift is forced to one. For shift bits $u,v$ on the two scratch targets, the remaining phase of a block is

$$
ua+vb+ab+ucg+v(1+c)h.
$$

Averaging the first two path bits $a,b$ gives a factor $1/2$ and phase $uv$. This leaves $uv+ucg+v(1+c)h$, with exponent one per block. The four shift contributions in order $00,01,10,11$ are $1/2,1/4,1/4,0$. Joint separation prices the blocks additively.

Add three independent fair triples, each XORing $xyz+x$ into the output. Each reduced triple has mean sign $1/4$ and maximum absolute Walsh coefficient $3/4$. Indeed $xyz$ is one on precisely one input, and adding $x$ permutes the transform. The three ratios bound the entire source sign by $1/27$, regardless of the number of previous blocks.

Finally expose the source bit only if $r\lor(st)$ holds for three fresh fair controls. This happens on five of eight assignments. In the other three the output is zero. The probability interval is

$$
\frac58\left[\frac{13}{27},\frac{14}{27}\right]
=\left[\frac{65}{216},\frac{35}{108}\right].
$$

Its upper endpoint is below $1/3$. Complementing gives a lower endpoint above $2/3$. At 32 blocks the active branch retained exponent 32. Three eight-entry transforms certified both outcomes without summing the 32 remaining components. Structural preprocessing still read the whole circuit. The exact uncomplemented probability is $315/1024$.

## 6. Why small contributions can carry the entire problem

**Many terms in one calculation.** For odd $n$, prepare $2n$ bits by H, apply the diagonal phase $(\sum_i x_i)(\sum_j y_j)$, apply H again, and read the parity of pair products on the resulting labels. The Fourier output is uniform on the four strings constant within each half, by the two-bit transform of $(-1)^{ab}$. Hence $p=1/4$.

The output-target shift must be one. Averaging the original internal bits requires even shift parity in each half. There are $2^{2n-2}$ surviving contributions, each of magnitude $2^{-n}$ by the full-rank quadratic readout. At $n=33$ the compiler processed 3,432 native gates, with $d=67$, $m=64$, fiber rank 66 and joint rank 130. One quadratic sum gave the exact sign $1/2$.

**A limit to constant-matrix grouping.** Replace the input phase by $g\sum_i x_i y_i$ for a retained fair guard $g$. Now all $2^{2n}$ data shifts survive. The derivative contains $g\sum_i(u_i y_i+v_i x_i+u_i v_i)$, so distinct shifts have distinct polar matrices. For nonzero shifts the average on the guard and input labels is $1/2$, and for zero shift it is one. A strategy requiring constant matrices per group needs exponentially many groups. A joint cut on $g$ makes both branches quadratic. The measured probability is $(1-2^{-n})/4$, since the guard switches between a zero string and a uniform Fourier output.

**An arbitrary source.** In the spread generator, prepare $a,b,g$ by H, apply the phase $abg$, apply H to $a$ and XOR its resulting bit $z$ times $1+b$ into a new target. Physically $z=bg$, so this contribution vanishes identically. Repeat on $n$ independent triples. The target can also receive a copy of any earlier source output.

After forcing the target shift to one, each new block gives conditional phase $uz+ubg+z(1+b)$. Averaging $z$ forces $b=1+u$. Then $ubg=0$ for either $u$, leaving a factor $1/2$ for each choice. Thus every source coefficient $c$ is replaced by $2^n$ copies of $2^{-n}c$, apart from zero coefficients. The total sign stays unchanged while the total squared mass falls by $2^{-n}$. Directly retaining $N$ terms gives absolute partial sum at most $N2^{-n}$. This defeats universal truncation by individual magnitude or total squared mass. Joint affine elimination removes the added scale. The construction is not a lower bound on algorithms allowed to exploit that structure.

## 7. Reproduce

Run `python history_balance_checks.py` with assertions enabled. For the interval experiment use

```python
from history_balance import condition
from history_balance_checks import gated_loss

print(condition(*gated_loss(32), ratio_bits=3, sums=0))
```

The [log](history_balance_checks.log) reports direct checks on small circuits, both winning labels, an early stop at saturation, and a 1,650-circuit replay with a 64-cell limit. It returned 1,564 exact probabilities, including all 657 promised inputs in that panel. Direct simulation placed the 86 abstentions inside the gap. An abstention by itself proves nothing. The default standalone `solve` uses 2,048 cells, 4,096 quadratic sums, joint parity depth one and 10,000 probes per parity search. The ratio test is opt-in. Existing compilers are unchanged.

The missing step is an affordable way to bound or combine overlapping contributions when neither a short parity list nor useful independent factors appear. The normalization law alone does not supply such a procedure or prove P = BQP.
