# Combining the checks before summing

[Previous forecast](predictive_compiler.md) · [Joint compiler](joint_compiler.py) · [Checks](joint_compiler_checks.py) · [Run log](joint_compiler_checks.log)

**Follow-up.** [Finding a minimum set of hidden parities](parity_sets.md) extends the single-parity test to several simultaneous parities and gives a complete search with a bound on discovery cost.

**Result.** The previous method priced $k$ independent quadratic checks at $2^k$ quadratic sums. Treating the selection bits as ordinary variables lets interference remove some of those bits, split independent calculations, or expose a single shared parity. There is an exact polynomial-time test for whether **one parity of any number of bits** makes the remaining phase quadratic on both branches. It tests at most seven candidates, regardless of the number of variables.

The compiler recovered all 28 earlier cases that exceeded the budget of 256 sums. The largest plan among those 28 now uses nine sums. This does not bound the cost of every circuit.

## 1. Use the compiler

Run in this directory with standard Python.

```python
from joint_compiler import solve
from joint_compiler_checks import hidden_parity

gates, output = hidden_parity(64)
answer = solve(gates, output, budget=2)
plan = answer['plan']
print(answer['label'], answer['probability'])
print(plan.source.evaluations, plan.evaluations, plan.stats)
```

Here the original price is $2^{64}$. The compiled parity has two cases, one constant and one quadratic sum. The full program computes the exact sign before converting it to a probability. The `method` field identifies the selected route. For diagrams and nested transfers the older compiler returns its own plan type.

## 2. Combining data and selection bits

Use the [previous declaration and simplification](predictive_compiler.md). The phase $F(x)$ and remaining zero checks $g_i(x)$ have Boolean degree at most two. There are $h$ Hadamards on one path. The signed expectation can be written as

$$
s=2^{-(h+k)}\sum_{x,t}(-1)^{P(x,t)},\qquad
P(x,t)=F(x)\oplus\bigoplus_{i=1}^k t_i g_i(x).
$$

Indeed the sum over one $t_i$ is two when its check passes and zero otherwise. The old calculation fixed every $t_i$ first. The new compiler keeps them symbolic and works on one polynomial of degree at most three. The normalization still includes all $k$ original multipliers, even after transformations remove them.

**Pair and cancel.** If a variable $u$ appears only in linear and quadratic terms, write $P=uL\oplus R$ with $L$ affine. Summing $u$ gives zero for $L=1$ and $2(-1)^R$ for $L=0$. When $L$ depends on a variable $v$, solve $L=0$ for $v$ and substitute its affine expression in $R$. This removes two bits, supplies a factor of two and preserves degree at most three. Either bit can be a data bit or a selection bit. A completely free bit contributes another factor of two.

The compiler also reuses the [earlier binary direction search](bqp_experiment_v5.py). If $D_wP(x)=P(x)\oplus P(x+w)$ is affine for nonzero $w$, pair assignments differing by $w$. Choose one member by setting a position where $w$ is one to zero. On those representatives the same affine cancellation rule applies. Vanishing of the quadratic part of the derivative is a linear system in $w$. The implementation searches its kernel for usable directions.

**Separate independent pieces.** After stripping constants and free bits, form a hypergraph in which each monomial joins its variables. Disconnected components give a product of signed counts. Evaluating the factors costs the sum of their individual prices. The compiler also uses the parity test below and can branch on a variable appearing in many triples. Every branch has fewer variables.

## 3. How to find a shared parity without trying every subset

Write $T_{ijk}$ for the coefficient of $x_i x_j x_k$ in $P$. If there are no triples, the quadratic evaluator is already sufficient. Otherwise pick one witness triple $a,b,c$ with $T_{abc}=1$.

Consider a parity $L(x)=\bigoplus_i l_i x_i$. The question is whether substituting $L=0$ or $L=1$ removes the entire cubic part. Any successful parity must contain at least one of $a,b,c$. Otherwise eliminating one of its bits leaves the witness triple untouched.

Suppose $l_a=1$, relabeling the witness if necessary. Solve for $x_a$ on a parity slice. For any $d$ outside the witness, the resulting coefficient of $x_b x_c x_d$ is

$$
T_{bcd}\oplus l_d T_{abc}\oplus l_b T_{acd}\oplus l_c T_{abd}.
$$

Setting this to zero and using $T_{abc}=1$ gives the symmetric formula

$$
l_d=l_aT_{bcd}\oplus l_bT_{acd}\oplus l_cT_{abd}.
$$

Thus every outside coefficient is determined by the three witness bits. There are only seven nonzero settings for these bits. The compiler generates those candidates and verifies each by exact substitution. The cubic part does not depend on the chosen parity value, since changing the constant in the substitution affects only terms of degree at most two. A passing candidate therefore works on both branches. The derivation proves completeness for a single parity. An affine offset would merely exchange the two branches.

## 4. Discovery cost and a second guarantee

The adaptive planner uses at most a configured number of recursive calls, by default $8B$ for a budget of $B$ quadratic sums. It checks the limit before processing a call. Each call performs polynomial work in the original input size. Each nonbranching elimination decreases the number of variables, and a cubic polynomial on $n$ variables has at most $O(n^3)$ monomials. Constants, signed counts and scaling factors have polynomial bit length. The plan is built before its leaf sums are evaluated.

If the adaptive plan is too expensive, the compiler can keep the earlier direct calculation when that fits. A further bounded search gives a guarantee for coordinate restrictions. Set $d=\lfloor\log_2 B\rfloor$. Choose any remaining triple. Every set of individual bits hitting all triples must contain one of its three members. Try each choice, removing the triples it hits and reducing the available depth by one. There are at most $1+3+\cdots+3^d$ search nodes, including failures. A successful set gives at most $2^d$ quadratic leaves, because fixing a member of every triple lowers every monomial to degree at most two.

Consequently a logarithmic-size cover by individual bits is sufficient for polynomial-time discovery and evaluation with appropriately scaled polynomial budgets. Finding one shared parity can be far cheaper than any such coordinate cover. A budget failure does not exclude a better adaptive plan or a different representation. The combined solver retains the previous fallbacks.

## 5. Families and limits

**Hidden parity.** Prepare $k$ bits $z_j$ and $k$ bits $y_i$ uniformly. For each $i$ compute the rejection bit $\bigoplus_j z_j y_i$ directly into scratch using $k$ CCX gates, apply a private masked test, and uncompute. No wire is dedicated to the parity of the $z_j$. The checks are linearly independent as polynomials because their terms use distinct $y_i$. Yet the joint cubic part factors as

$$
\left(\bigoplus_j z_j\right)\left(\bigoplus_i t_i y_i\right).
$$

A coordinate cover requires at least $k$ bits, since the triples $z_i t_i y_i$ are disjoint. The parity test finds one cut. On even parity all checks pass. On odd parity all $y_i$ must be zero. The resulting sign before an output flip is $1/2+2^{-(k+1)}$. Both complemented and uncomplemented examples are promised. The sign is established independently of the compiler.

**Independent triples.** For checks $x_i y_i=0$ on disjoint uniform pairs, each joint component is one triple $t_i x_i y_i$. Each contributes a signed count of six on eight assignments, giving $s=(3/4)^k$. The implementation needs $k$ quadratic sums and $k$ constant branches for $k\ge 2$. These are algebra checks, including inputs inside the promise gap.

No single parity can eliminate two disjoint triples. A stronger limitation holds if one insists on fixing a list of $d$ parities before doing any factorization. Let $W$ be their common zero subspace, of codimension at most $d$. The projection of $W$ onto the $k$ first coordinates of the triples has dimension at least $k-d$. By setting independent pivot coordinates to one, choose $w\in W$ active on at least $k-d$ triples. The quadratic part of $D_w P$ has a binary polar matrix of rank two on each active triple and zero on inactive ones. Its total rank is at least $2(k-d)$. If $P$ becomes quadratic on $W$, this derivative is affine there. Its polar matrix then vanishes on $W\times W$ and has rank at most $2d$, by choosing a basis starting with $W$. Hence $d\ge k/2$. Factoring components avoids that cost. This is a limitation of a fixed list of parity cuts, not a lower bound for the full compiler.

## 6. Reproduction

Run `python joint_compiler_checks.py`. The [log](joint_compiler_checks.log) lists every formerly over-budget case. Direct prices are the counts that would have been required by the earlier formula. The previous solver actually used its path fallback on these inputs.

| Check | Result |
| --- | --- |
| 1,650 native circuits | All exact against simulation. 492 selected the joint calculation and 1,158 kept the direct calculation. |
| 28 previously over budget | 4 YES, 3 NO, 21 GAP. Direct price 350,208 sums, joint price 56, maximum nine per input. |
| Planning those 28 | 112 recursive calls, 461 ordinary pairing steps, 34 direction pairings, 21 single-bit shortcuts and 21 other binary splits. |
| 420 random polynomials on 3–8 bits | Every signed sum checked against enumeration. For all 356 with cubic terms, the parity test was compared with all possible parities and the coordinate search with exhaustive covers at a sampled depth. |
| Hidden parity through 64 checks | Both output labels verified by formula at every tested size. Small cases also checked by simulation. |
| Previous split pairs at 4, 16 and 64 pairs | Six sums instead of 16 at each tested size. |
| Both archived 22-test circuits | Retained the nested route and the correct labels. |

A zero price means a constant or cancellation was proved during planning. It does not mean zero work. The final log line times both complete solvers on the same 28 inputs, alternating order for ten trials. It excludes input generation and reference simulation. Timing depends on the machine. The ratio of scheduled sums is not a runtime ratio.

The remaining question concerns connected cubic phases without a small coordinate cover or a shared parity. The adaptive tree can still grow exponentially. The current proof does not bound that tree for all promised inputs.
