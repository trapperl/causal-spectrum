# Predicting expensive diagrams before building them

[Previous rewrite pass](rewrite_compiler.md) · [Predictor and compiler](predictive_compiler.py) · [Checks](predictive_compiler_checks.py) · [Run log](predictive_compiler_checks.log)

**Follow-up.** [Combining the checks before summing](joint_compiler.md) recovers the 28 over-budget cases and proves that seven candidates suffice to find any single parity that makes the joint phase quadratic.

**Result.** Two quantities can be computed directly from gates. One certifies a minimum size for the previous ordered Boolean diagram. The other gives the exact number of quadratic sums scheduled by a different calculation. The second can stay small when the first is exponential. Section 5 proves this happens on a family of promised circuits for **every variable order** of the diagram representing a particular wire.

The two quantities have different meanings. A small diagram lower bound gives no assurance that construction will finish. A large number of quadratic sums describes this particular rewrite and says nothing about the best possible algorithm.

## 1. Try the forecast

Run from this directory with standard Python.

```python
from predictive_compiler import forecast, solve
from predictive_compiler_checks import split_pairs

gates, out = split_pairs(64)
plan = forecast(gates, out)
print(plan.warning.minimum_nodes, plan.evaluations)
print(plan.sign(budget=16))
print(solve(gates, out)['label'])
```

Here the lower bound is $2^{64}$ nodes, including terminals. The alternative uses 16 quadratic sums on 265 live binary variables. Each sum takes polynomial work in the number of variables. The counts refer to different units of work.

`forecast` uses the [previous path pass](rewrite_compiler.md) preprocessing and next-use ordering by default. Set `reorder=False` to inspect the supplied order. It builds no decision diagram. The warning reports a one-based processed operation, the target wire in that stream and the number of relevant variables to the left of a witnessing cut. The returned plan can be evaluated separately.

`solve` tries the quadratic calculation within a default budget of 256 sums and 2,048 symbolic variables. If unavailable, it tries the [nested compiler](function_compiler.md). If that also declines, it skips the previous path diagram when a completed forecast already proves it exceeds the node budget. Otherwise it can still try that diagram. Failure of all routes gives UNRESOLVED. A completed calculation reports the exact probability and YES, NO or GAP.

## 2. A warning from the gates

Consider a wire whose Boolean value is a polynomial of degree at most two in the original path bits. Split the variable order into a prefix $x$ and a suffix $y$. Over the binary field write

$$
q(x,y)=a(x)\oplus b(y)\oplus x^T M y.
$$

The matrix $M$ has a one for each cross term. Let $r$ be its binary rank. As the prefix varies, the residual functions of $y$ number between $2^r$ and $2^{r+1}$. Indeed, $x^TM$ assumes $2^r$ distinct values. Distinct linear parts cannot be made equal by changing the constant $a(x)$. For each linear part there are at most two choices of that constant.

In the previous ordered diagram each distinct residual needs a distinct handle, even when some variables are skipped. The implementation uses ordinary Boolean nodes without complemented edges and counts both terminal handles. Consequently $2^r$ is a certified lower bound on the total nodes needed to hold that function. The rank calculation uses elimination over bits and does not enumerate the prefixes.

The scan checks the first path's classical wire updates whenever their forms contain no auxiliary variables. Irrelevant variables can be omitted from an order. The two paths interleave fresh variables, which preserves the order within the first. The scan keeps the strongest detected rank. It can miss expensive higher-degree expressions, intermediate Boolean operations, final checks and combinations of phases. On the eight-pair stress test it proves only 256 nodes although the actual pass exhausts 100,000. It is a sufficient warning, not an exact memory estimate.

## 3. A different calculation with a known price

Start with the same two paths, final equality checks and output phase as in the previous pass. In the private-mask case apply the zero tests on one path. With $h$ Hadamards on one path, the original normalization is $2^{-h}$. Keep wire values, checks and phase as binary polynomials of degree at most two. Boolean variables satisfy $x^2=x$.

**Name a function only when needed.** Suppose a product is about to multiply a nonlinear value $f=\ell\oplus Q$ by another nonconstant expression. Here $\ell$ is affine and $Q$ is the degree-two part. Declare a fresh bit $z$, impose $z\oplus Q=0$ and use $\ell\oplus z$ in this product. Reuse the same name whenever the identical quadratic part recurs. Apply this to both operands as needed. Their product now has degree at most two. This also handles a Hadamard's phase contribution, the product of its old value and its new path bit.

Each original path assignment has exactly one consistent extension to the names in declaration order. The new bits carry no Hadamard normalization. Thus the exact sign has the form

$$
s=2^{-h}\sum_x (-1)^{F(x)}\prod_i[g_i(x)=0],
$$

where $x$ includes both path bits and auxiliary bits. All functions now have degree at most two. This representation works for every native gate list given enough space.

**Reduce the equations.** Eliminate duplicate and dependent equations by binary row operations on the full polynomials, taking degree-two pivots first. A constant-one equation proves that the sum is zero. An affine equation with a variable fixes that variable as an affine expression. Substitute it everywhere and remove the variable. If a variable occurs in a check and appears only linearly throughout the phase and checks, it can also be solved as a quadratic expression. XOR the defining equation into every use. Neither rule raises the degree. Each elimination removes a uniquely determined bit with no multiplier. Repeat until no rule applies.

**Price the remaining problem.** Let $k$ independent equations remain. Expanding each indicator as $(1+(-1)^{g_i})/2$ gives

$$
s=2^{-h-k}\sum_{\lambda\in\{0,1\}^k}
\sum_{x\text{ live}}(-1)^{F(x)\oplus\bigoplus_i\lambda_i g_i(x)}.
$$

The plan schedules exactly $2^k$ quadratic sums, or zero if inconsistent. The implementation moves between selections in Gray-code order, changing one equation at a time. The inner sums can involve an arbitrarily large number of quadratic terms.

To evaluate one sum, choose a quadratic term $uv$ and write the polynomial as $uv\oplus uA\oplus vB\oplus C$, with $A,B$ affine in the other variables. Summing over $u,v$ yields $2(-1)^{C\oplus AB}$ pointwise. The new phase is still quadratic. Repeat until affine. Any nonconstant linear part cancels the sum. Otherwise the constant fixes the sign and every remaining free variable contributes a factor of two.

**Total work.** For $G$ gates there are $O(G)$ path bits and names, since every operation introduces at most a constant number. Each polynomial stores at most quadratically many monomials. All candidate cuts, row operations, substitutions and failed pivot searches cost polynomial work in $G$. At most linearly many variables are eliminated. Integer counts use $O(G+k+1)$ bits. The total time of this route is $\mathrm{poly}(G)(1+2^k)$, with polynomial space, since only one selected phase is needed at once. This proves polynomial time for families on which the computed $k=O(\log G)$, with adequately scaled budgets. In general $k$ may grow linearly.

## 4. When the old ordering heuristic fails

Take $n$ data bits and two guards $c,d$, all mixed by H. Compute any quadratic Boolean polynomial $Q$ of the data into scratch using X, CX and CCX. Compute $cd$ separately. Use the two results to flip a minus ancilla and uncompute the scratch. Apply H again to all data and guard bits. Require them all to be zero through the private-mask readout. If $b$ is an optional final output complement, the sign is

$$
s=(-1)^b\left(\frac34+\frac14\,\mathbb E_x(-1)^{Q(x)}\right)^2.
$$

This follows by averaging the phase over the guards and squaring the return amplitude. For the general $Q$ this formula does not assume a promise.

**Why at most 16 sums suffice.** On each of the two paths the only nonlinear controls that need names are the quadratic part of $Q$ and the guard product. There are at most four name equations in total. The zero tests and endpoint equalities for the data and guards are affine in the final H bits. Scratch is uncomputed. The equality of the two minus-ancilla outputs contains their two path bits only linearly. Neither bit is multiplied anywhere else, so this equality can be eliminated too. Equivalently, in the row reduction its degree-two terms on the new names are absent from every defining equation. The only remaining independent nonlinear equations come from the four definitions. Consequently $k\le4$, independently of the number, density or ordering of interactions in $Q$.

For the earlier matched pairs, next-use sorting reduces the detected rank from $r$ to one. To test the predictor where sorting fails, take $n=2r$ and

$$
Q=\bigoplus_{i=1}^r(a_i\oplus b_i\oplus a_i b_i).
$$

Accumulate the linear terms first, all $a$ then all $b$, before accumulating the products. Next-use sorting preserves this separation. The cross matrix is the identity, giving a lower bound of $2^r$ nodes. A single pair has mean sign $-1/2$, so the exact sign is $(-1)^b(3/4+(-1/2)^r/4)^2$. Both output versions are promised for all $r\ge1$. At $r=64$ the forecast certifies at least 18,446,744,073,709,551,616 nodes for the previous path representation. The new plan has four checks. This is a lower bound from the gates. No attempt was made to allocate that many nodes.

## 5. An exponential separation for every order of the data variables

This statement concerns the diagram for the explicit wire $Q$ built by the previous path pass. It does not constrain algorithms that avoid materializing that wire.

For $n=2m$, choose each unordered pair term in $Q$ independently with probability $1/2$. For any fixed balanced cut, its $m$ by $m$ cross matrix is uniformly random. There are at most $2^{2mt}$ binary matrices of rank at most $t$ since each admits a factorization into an $m$ by $t$ matrix times a $t$ by $m$ matrix. Taking $t=\lfloor m/4\rfloor$, the probability that **some** balanced cut has rank at most $t$ is bounded by

$$
2^{2m}\,2^{2mt-m^2}\le 2^{2m-m^2/2}.
$$

This is below one for $m>4$. Hence for every sufficiently large even size there is a $Q$ with rank greater than $t$ across every balanced partition. Every variable order passes through such a partition. Other variables interspersed in the order do not affect this wire. Its diagram needs at least $2^{t+1}$ nodes, whereas the quadratic route still needs at most 16 sums.

**Promise check.** For a cut of rank $r$, put $B=\mathbb E_{x,y}(-1)^{a(x)\oplus b(y)\oplus x^T M y}$. Cauchy-Schwarz in $x$ and expansion of the inner square give

$$
|B|^2\le\mathbb E_x\left|\mathbb E_y(-1)^{b(y)\oplus x^T M y}\right|^2
\le\Pr_{y,y'}[M(y\oplus y')=0]=2^{-r}.
$$

The middle inequality holds because averaging a nonconstant binary linear sign over $x$ gives zero. At rank at least two, $|B|\le1/2$, so the full sign magnitude is at least $(5/8)^2>1/3$. This proves the separation on promised inputs of both labels. The count is an existence proof. The compiler does not need to search over all cuts to evaluate these inputs.

## 6. Checks and scope

Run `python predictive_compiler_checks.py`. The [recorded output](predictive_compiler_checks.log) includes the following checks.

- For 320 small quadratic functions, compare the signed sum against the truth table and count the distinct residual functions at every cut.
- For 1, 2, 4, 8, 16, 32 and 64 pairs, compare the two order forecasts on the earlier family and verify the new split-pair family with both output complements. The latter exceeds the old 100,000-node budget already at eight pairs. Both families have independent exact formulas.
- On six dense examples through 64 variables, verify the squared bias by the kernel of the symmetric binary matrix of pair terms. For homogeneous quadratic $Q$, summing over differences $z$ gives $(\sum_x(-1)^{Q(x)})^2=2^n\sum_{z\in\ker A}(-1)^{Q(z)}$. On this kernel $Q$ is linear, so the last sum is zero or the kernel size. Through 18 variables also check the signed bias by enumeration. The 18-variable example had minimum rank six over all 24,310 balanced cuts up to complement.
- Replay 1,650 earlier small circuits against the independent native state simulator. The quadratic route answers 1,622 within its default evaluation budget. The previous path compiler answers 28. Both archived 22-test examples retain their answers through the nested route.

**Open cost.** The price of this rewrite depends on the remaining independent quadratic checks. It can be high even on a circuit whose earlier diagram is small. The 1,650-case replay reached 18 checks. A useful next step is to determine which checks can be summed independently or removed jointly before paying for all binary selections. The current results give no universal polynomial-time decision procedure.
