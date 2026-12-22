# Paying for every representation change

[Previous cancellation bound](cancellation_budget.md) · [Compiler](rewrite_budget.py) · [Tests](rewrite_budget_checks.py) · [Run log](rewrite_budget_checks.log)

Next · [When simultaneous parity cuts fail](product_compiler.md)

**Result.** There is a polynomial work bound for the entire pass below, including rejected rewrites and all branches of accepted ones. A closed calculation determines the winner on every promised input it covers. The pass can also stop with an open calculation. A universal guarantee would additionally require a proof of progress whenever the interval still permits both answers.

The two quantities that matter have different jobs. The output sign survives exact changes of representation. The remaining work allowance must decrease when the compiler does work. A single quantity that is unchanged under every equivalent representation cannot also decrease strictly on any such change.

## 1. Run it

Use Python 3.10 or later in this directory.

```python
from block_compiler_checks import chain
from rewrite_budget import solve

answer = solve(*chain(32), fallback=False)
print(answer['label'], answer['interval'])  # NO, [3/16, 1/4]
print(answer['trace'])
print(answer['stats'])
```

The trace lists the operation, the incoming scale exponent, the degree statistic, the incoming allowance, the sum passed to distinct children and an optional parity mask. The statistics include rejected cuts and intermediate slice constructions. The default entry point reserves a separate bounded attempt at the [old representation](cancellation_budget.md) if the first interval is inconclusive. Set `fallback=False` to isolate the new result.

## 2. Preserve the answer and its uncertainty

The [gate declaration](predictive_compiler.md) gives Boolean polynomials over the binary field. A task with phase $F$, checks $q_i$ and exponent $d$ represents

$$
S=2^d\mathbb E_x\left[(-1)^{F(x)}\prod_i [q_i(x)=0]\right].
$$

Initially $S=1-2p$ and $d$ is the live variable count before check multipliers minus the number of path Hadamards. The average is uniform over all live bits. A child may have $|S|>1$ and need not satisfy the promise.

* Invertible affine changes of variables, invertible row operations on the checks and adding a check to the phase preserve $S$. Removing redundant check rows is also exact.
* A definition $z=f(x)$ with no $z$ on the right has exactly one valid extension per $x$. Substitute it throughout, remove the check and the bit, and **decrease $d$ by one**. This factor is necessary because exactly half of the two possible extensions survive.
* On splitting by $k$ independent parities, each assignment has weight $2^{-k}$. The exponent of each child stays unchanged. If the same child occurs several times, add its weights. All weights here are nonnegative.

At every intermediate step the root sign equals the sum of the evaluated terms and the weighted open terms. The weights of the complete frontier, including evaluated leaves, sum to one. If leaf $i$ has sign interval $[l_i,u_i]$ with weight $w_i$, a rigorous root interval is

$$
\left[\sum_i w_i l_i,\ \sum_i w_i u_i\right].
$$

In particular a radius of at most $1/4$ on every branch gives radius at most $1/4$ at the root at any depth. The two promised sign regions are separated by $2/3$. An interval of width at most $1/2$ cannot meet both. At the root only, convert the sign interval to a probability interval and intersect with $[0,1]$. The unconditional label requires containment in YES, NO or GAP. The separate field `promise_label` records a conclusion that requires the promise when the unconditional label is unresolved.

## 3. A work allowance that detects transferred costs

Let $U$ be the linear span of the phase and all checks. Write $r_j$ for the dimension of its image after discarding all coefficients of degree below $j$. The representation allows degree at most four. Compute

$$
\rho=r_3+r_4,\qquad W=\big(1+3\max(d,0)+\rho\big)^2.
$$

These numbers come from binary elimination. The coefficient three is a design choice. It lets one removed definition pay for up to two new units of high-degree rank with a strict decrease while $d$ is positive. The square allows two sufficiently smaller children to fit. Neither choice is asserted optimal.

**Invariance.** The space of degree below $j$ is preserved by every invertible affine change and its inverse, so the quotient rank $r_j$ is preserved. Row operations and adding a check to the phase preserve $U$. Thus harmless relabeling cannot earn work credit. A restriction to a parity slice cannot increase either rank, since it induces a linear map on the quotient. This fact by itself would be insufficient because there are two slices.

**Acceptance rule.** For a proposed transformation with children $C_i$ require

$$
1+\sum_i W(C_i)\le W(\text{parent}).
$$

The implementation checks the cost before pooling identical siblings. It then gives the pooled children their actual allowances. A terminal or open node gets no children. Any unassigned difference is retired permanently. Hence at every step

$$
\boxed{\text{nodes processed}+\text{retired allowance}
+\sum_{C\ \mathrm{pending}}W(C)=W(\text{root}).}
$$

The code asserts the identity after each step. It cannot spend savings twice or reset the allowance at a switch. If the cost of processing one node is at most $P(N)$ bit operations for explicit input size $N$, the primary pass costs at most $P(N)W(\text{root})$ plus preprocessing. The remaining obligation is to prove such a polynomial $P$. Counting only accepted steps would miss the principal risk.

## 4. Bound the cost of one node

The declaration introduces at most a linear number of variables and checks in the gate count. Thereafter these counts never grow. The initial rank statistic is zero, so $W(\text{root})=O((N+1)^2)$. The following bounds concern the default cutoff and sufficiently large space for the polynomial-sized data.

**Substitution.** Reduce the check equations to echelon form, using integer monomial masks as the column order. If the largest mask of a row is a single bit, every other term uses earlier bits. Take such definitions in descending pivot order. This is one deterministic trial per node. Even the first substitution that exceeds degree four multiplies a polynomial number of terms of bounded degree. Reject immediately on overflow and retain the original task. Otherwise recompute the ranks and require the work inequality. This prevents trading a lower exponent for an unrestricted increase in expression size.

**One parity.** Try individual coordinates and at most 15 proposals per high-degree row. For a witness of degree $j$, the latter come from nonempty subsets of its $j$ positions and the coefficients differing in one position, extending the [cubic construction](joint_compiler.md). Every proposal is tested by actually constructing both restrictions. Completeness of this list for arbitrary beneficial parities is not assumed.

**Several parities.** Put $w=(1+3\max(d,0))^2$. A batch that leaves degree at most two on every slice has $2^k$ children of price $w$ before merging. Only try sizes with $2^k w\le W-1$. Thus $k\le\log_2 W=O(\log N)$, and even building all intermediate binary slices takes fewer than $2^{k+1}$ constructions per proposal.

Two searches share that size limit.

1. For each row of top degree $j\in\{3,4\}$, contract its top alternating form against all coordinate tuples of length $j-1$. The resulting linear forms span the annihilator of its radical. If that span has dimension $j$, the form on the quotient is a nonzero top form, so in suitable coordinates it is the product of those $j$ independent linear forms at top degree. Enumerate its at most 15 nonzero linear factors. Count how many rows contain each factor and try the spans above successive frequency thresholds, highest first, stopping when the dimension exceeds the budget. There are polynomially many proposals. Lower terms and all actual slices are verified. A particular basis of check rows can affect which proposals are discovered.
2. For a complete **coordinate** search, choose any three still-free positions from a monomial that would retain degree above two. At least one of these three positions must be fixed. Otherwise the coefficient of a surviving high-degree monomial is a nonzero Boolean polynomial of the fixed bits, so it cannot vanish on every assignment. Branch on the three possibilities. Iterative deepening through $k$ costs $O(3^k)$ visits, polynomial under the size limit. Finding one coordinate cover suffices because every successful cover at that depth has the same price before pooling.

**Terminal work.** When the checks and phase have degree at most two, introduce the check multipliers and run the polynomial affine reductions of the previous pass. They never increase $d$. A remaining quadratic sign needs only one quadratic sum. Otherwise allow the [cancellation algorithm](cancellation_budget.md) at reduced exponent $d'$ at most the square root of the bit length of the initial live count, rounded down. Use squared-bias threshold $4^{-d'}/16$. A strict exclusion proves $|S|<1/4$ even for an unpromised child. Otherwise evaluate the verified quadratic slices exactly. Replacing the earlier threshold denominator 9 by 16 changes the proof by a constant. Its bound $2^{O((1+\max(d',0))^2)}\mathrm{poly}(N)$ is now polynomial. A custom larger cutoff with no practical caps can lose this guarantee.

All comparisons and accumulations use exact integers and dyadic fractions of polynomial bit length. A trial that fails has already been charged as part of the polynomial bound per node. No search is recursive on unpriced circuit evaluations. A terminal cap is 4,096 rank tests and 4,096 sums per attempted leaf by default. With `cap=None` and the default cutoff the analytical bound still applies. The default 2,048-variable declaration limit is configurable. If the primary result is unresolved, the optional fallback makes **one** extra attempt on the original input with 10,000 rank tests and 512 sums. That cost is added once outside the tree and never restarts the new pass.

**Consequence.** The pass always runs in polynomial time with the stated settings. If every reached task closes, it decides every promised input in that class. An open leaf still supplies the trivial range permitted by the phase and exponent. Sometimes the aggregate interval is enough even then. An inability to close all tasks is a failure of coverage, not evidence for either winner.

## 5. The 32-link result

The earlier [guarded chain](block_compiler.md) has definitions $a_i=x_i y_i+x_{i+1}$ in the mixed data coordinates and checks $g a_i=0$. The earlier fixed-list calculation scheduled $2^{44}$ quadratic sums and stopped at its limit. That was an estimate for a particular representation. The older gate-level guard pass already knew the winning label.

The new calculation starts with $d=32$. Substitution removes 32 defined bits and leaves 32 independent cubic rows $g(x_i y_i+x_{i+1})$. This trades $d=32,\rho=0$ for $d=0,\rho=32$. Splitting on $g$ makes both systems quadratic or simpler.

| Step | Incoming allowance | Total passed to children |
| --- | ---: | ---: |
| Substitute all 32 definitions | 9,409 | 1,089 |
| Split the guard | 1,089 | 2 |
| Resolve the inactive branch | 1 | 0 |
| Bound the active branch | 1 | 0 |

The inactive sign is one. The active sign is nonnegative because its phase is zero, and the cancellation test bounds it above by $1/4$. Averaging gives $s\in[1/2,5/8]$ and $p\in[3/16,1/4]$. The complemented interval is $[3/4,13/16]$. The new route tried 65 cuts, rejected 64, used 11 contraction rank tests and executed zero quadratic sums. Its four processed nodes include polynomial work. The allowance is not a timing ratio.

## 6. Why several changes may need to be priced together

Take $k\ge4$ data pairs $x_i,y_i$ and three pairs of independent fair guards $a_j,b_j$. The [gate generator](rewrite_budget_checks.py) tests $(a_jx_i)(b_jy_i)$ for every $i,j$ with a fresh private mask. It can also make each guard a parity of four independent inputs. After substituting product definitions, the checks are

$$
a_j b_j x_i y_i=0.
$$

Their top forms are independent. At $d=0$ the allowance is $(6k+1)^2$. The uncomplemented sign is $27/64+(37/64)(3/4)^k$, since all three guard products are off with probability $27/64$. This whole family is promised.

**Every single parity is too expensive at this stage.** Consider the top quartic forms as exterior products of independent coordinate forms. This is valid because a repeated variable lowers Boolean degree and the sign in the determinant disappears over the binary field. Restricting to either affine slice of a nonzero linear form $L$ loses exactly the top forms divisible by $L$, equivalently the kernel of multiplication by $L$ in the exterior algebra. To see this, take $L$ as the first coordinate. The lost terms are precisely those containing it.

* If $L$ has a nonzero component on the data, wedging that component with the disjoint data pairs has kernel dimension at most one on their span. A nonzero sum of two or more disjoint pairs has alternating rank at least four, whereas a two-form divisible by one linear form has rank at most two. Two independent kernel elements supported on single pairs would also put their sum in the kernel. The three guard pairs are independent, so at most three quartic dimensions disappear. The data and guard parts of the wedge cannot cancel because their numbers of data slots differ. Each child has $\rho\ge 6k-6$, so their total price is at least $2(6k-5)^2>(6k+1)^2$.
* A parity involving only guards loses nothing unless it lies in the span of one guard pair, by the same rank argument. Then the other two pairs retain $2k$ quartics. On at least one slice the affected pair product becomes a nonconstant linear function, contributing $k$ additional independent cubics. The two prices total at least $(4k+1)^2+(5k+1)^2>(6k+1)^2$. An extra independent dummy direction in the parity would preserve every top form.

**One simultaneous change fits.** Every nonzero form in a guard pair occurs in $k$ top factor spaces. Every nonzero form in a data pair occurs in three. A form mixing the two kinds occurs in at most one. Thus the highest-frequency forms span exactly the six guard directions. This argument applies to the displayed rows under any invertible linear mixing of the input coordinates. The compiler verifies all 64 assignments. Every child has price one, and only two distinct tasks remain in the tested coordinates. The implementation counts 126 intermediate and final slice constructions before pooling 62 duplicate leaves.

At $k=8$ the maximum batch size is 11 bits. When each guard is a parity on four private inputs, fixing coordinates to remove all terms of degree above two requires at least 16 bits. Indeed, unless both inputs of every data pair are fixed, some pair leaves at least one input free. If it leaves two free, all 24 guard inputs must be fixed. If the worst pair leaves one free, at least eight data inputs and at least one entire four-bit guard per guard pair must be fixed. Keeping both data bits fixed throughout costs 16. The coordinate search exhausted 398,569 visits. The factor search found a six-dimensional span on its first trial.

## 7. Other verification and the open step

Run `python rewrite_budget_checks.py`. The [recorded run](rewrite_budget_checks.log) includes the following checks.

* For 216 small tasks, exhaustive evaluation checked the sign, splits and intervals under changes of coordinates and equation rows. Every attempted substitution returning a task was checked against enumeration. Resource limits and the distinction between a promise-only answer and an unconditional interval were exercised.
* Of 1,650 earlier native inputs the primary pass settled 1,636 unconditionally. The bounded fallback settled the other 14 using 28 rank tests and 220 quadratic sums. All labels agreed with direct simulation. This comparison checks labels and intervals, not exact probabilities on every input.
* For $z_{ij}=x_i y_j+x_j y_i$, substitution makes $z_{ab}z_{cd}+z_{ac}z_{bd}+z_{ad}z_{bc}$ vanish because every expanded monomial occurs twice. The tests checked these identities at sizes 5, 6 and 8, both complements and perturbations of one equation. The compiler uses ordinary Boolean substitution without a special rule for this identity.
* A direct task with ten disjoint cubic checks leaves an open node. Even a coordinate cover requires at least ten fixed bits, while the allowance is only 121. This illustrates a limitation of the rules. It is not a lower bound on arbitrary decision algorithms.

The open step is a guarantee that a decisive interval or an affordable group of rewrites can always be found when the two promised outcomes are still possible. Invariance of the allowance under affine relabeling does not imply invariance of the search strategy. Neither the polynomial accounting theorem nor the tests establish P = BQP.
