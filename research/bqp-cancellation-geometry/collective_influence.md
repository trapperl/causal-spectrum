# Bounding unresolved relationships together

[Previous interval method](interval_refit.md) · [Aggregate calculations](collective_influence.py) · [Joint Gram certificates](joint_completion.py) · [Tests](collective_influence_checks.py) · [Run log](collective_influence_checks.log)

**Follow-up.** [Recursive shortening](recursive_shortening.md) combines all repeated lengths, verifies one error bound for the final weighted sum and proves a limit on how far noisy scalar queries can shorten the chain.

**Two ways to leave individual numbers unknown.** First, one Gram matrix describes all jointly possible signs of a list of projection products. It can use an interval for a weighted sum without knowing any of its summands. Second, for any number of tests, the average sign after independently skipping each projection with probability $1/4$ determines the promised winner. Additive error $1/12$ in that one average is safe. Section 4 gives a different signed statistic involving only subchains of length $O(m/\log m)$.

The results are for orthogonal projections. Computing an aggregate from arbitrary gates may still be expensive. Shorter products need not satisfy the original promise and the same data gates may still be needed.

## 1. Model

Use the [private-mask reduction](projection_influence.md) and [multiple-accumulator construction](joint_turns.md). Let $v$ be a unit vector, $P_i$ an orthogonal projection, $Q_i=I-P_i$, and

$$
s=\langle v,P_m\cdots P_1v\rangle=1-2p.
$$

The gates in this project are real. Restore any final output flip after the calculation. NO requires $s\ge1/3$ and YES requires $s\le-1/3$ before such a flip. A subchain keeps the original relative order of the retained projections. Its sign is defined without any promise. Each occurrence counts separately, including any virtual controlled projections in the multiple-target reduction. Skipping a projection means replacing that occurrence by the identity in this representation.

## 2. An exact joint model for unknown overlaps

Take the target word and any auxiliary words whose signs occur in observations. A word lists projection IDs in chronological order. Use one node for each distinct prefix, including the empty prefix 0. Write $x_0=v$ and let an edge $a\to b$ of color $j$ mean $x_b=P_j x_a$. The following constraints on a **single** Gram matrix $X$ describe exactly what can happen if the only gate information retained is equality of projection IDs.

* $X\succeq0$ and $X_{00}=1$.
* For every pair of edges $a\to b$ and $c\to d$ of the same color, including an edge paired with itself, impose $X_{ad}=X_{bd}$.
* The sign of a word ending at $b$ is $X_{0b}$. An observed interval for a weighted sum of signs becomes two linear inequalities.

**Proof of exactness.** The second condition says that the part removed on any use of a projection is orthogonal to the outputs of every use of that projection. Hence it is necessary. Conversely, realize any feasible Gram matrix by real vectors. For each color take the orthogonal projection onto the span of all its output vectors. For an edge of that color, $x_b$ lies in the span and $x_a-x_b$ is orthogonal to it. Thus the constructed projection maps $x_a$ to $x_b$ simultaneously on every edge. Induct through the prefixes. Every feasible sign is realized by a projection chain in dimension at most the number of nodes. This also proves the feasible set is bounded since the vectors have norm at most one.

Maximizing and minimizing the target entry over this set gives the exact worst cases **for the supplied information**. The feasible set can include projections unavailable to the actual gates. Known circuit identities can shrink it further. A mixed overlap of two projected words is itself a sign of a word, by reversing the left word and using self-adjointness. Linear combinations, including those from earlier basis recipes, can be entered as weighted observations when their expansion is affordable.

**Verification without solving for the missing entries.** For each word ending at $b$,

$$
\|x_b\|^2+\sum_{a\to d\text{ on its path}}\|x_a-x_d\|^2=1.
$$

Let $R$ denote the average of these quadratic forms over distinct endpoints and the input norm form. It is positive definite because the input and all differences must vanish at a zero. Its value on feasible data is one. Let $C$ be the target form, $E_i$ the equality forms with value zero and $D_j$ the inequality forms with nonnegative value. A certificate for $\sigma s\le U$ is

$$
UR-\sigma C-\sum_i y_i E_i-\sum_j t_j D_j\succeq0,
\qquad t_j\ge0,\qquad \sigma\in\{-1,1\}.
$$

Pair this matrix with $X$ to verify the bound. The implementation searches numerically for multipliers using a smoothed largest eigenvalue, then rounds the multipliers to rationals and **requires exact positive pivots** after clearing denominators. Failure to find a strict certificate falls back to the trivial upper bound 1. The search need not attain the optimum. A witness can be verified without the numerical optimizer. The matrix size scales with the number of listed prefixes, so explicitly listing exponentially many observations would defeat this approach.

On the word $ABCD$, the geometry alone permits both winners. Adding just

$$
-9/128\le (s_{AC}+s_{BD})/2\le-8/128
$$

certifies YES. The [four-test example](joint_turns.md) lies in that interval. On the word $(ABC)^8$ the solver certifies $p<0.523$ from the pattern alone, with all scalar overlaps unspecified. This excludes YES under the promise even with 24 tests.

## 3. One average over all deletion patterns

The following bound avoids listing the subsets. Choose independent skip probabilities $0\le r_i\le r<1$. Let $t$ be the mean sign of the resulting random ordered subchain, including the empty subchain with sign one. Then

$$
\boxed{\frac{t-r}{1-rt}\le s\le\frac{t+r}{1+rt}.}
$$

For an interval on $t$, substitute its lower endpoint on the left and upper endpoint on the right. There is no factor of $m$ in this bound. It concerns the **mean**. A particular deletion pattern can change the answer.

**Proof.** The case $r=0$ is immediate. Otherwise complexify the vector space and define

$$
F(z)=\langle v,(P_m+z(r_m/r)Q_m)\cdots(P_1+z(r_1/r)Q_1)v\rangle .
$$

Orthogonality makes every factor a contraction on $|z|\le1$. Thus $|F(z)|\le1$. Also $F(0)=s$ and $F(r)=t$ by independence and the identity $(1-r_i)P_i+r_i I=P_i+r_i Q_i$. For $|s|<1$ the function $(F(z)-s)/(1-sF(z))$ maps the disk to itself and vanishes at zero. Dividing by $z$ and applying the maximum modulus principle gives modulus at most $|z|$ for the original fraction. For $|s|=1$ the function $F$ is constant. Rearranging on the real axis proves the claim.

For $r=1/4$, NO implies $t\ge1/11$ and YES implies $t\le-1/11$. Therefore an estimate within $1/12$ has the correct sign. More generally the margin is $(1-3r)/(3-r)$ for $r<1/3$. These implications do not turn the subchains into promised inputs.

**A direct influence budget.** If $s_{-i}$ denotes the full sign with just test $i$ removed, then

$$
\sum_i |s_{-i}-s|\le1-s^2.
$$

Indeed choose the sign of each perturbation $zQ_i$ separately to make all first derivatives nonnegative. The same disk argument bounds their sum by $1-s^2$. This bound alone does not justify deleting many tests at once. The full disk calculation includes their higher-order interactions.

**Gate evaluation.** The native solver contracts one network in which every pass filter is replaced by a filter of weight one on pass and $r_i$ on rejection. The weights are dyadic, the tables integral after denominators are cleared, and shared selector bits remain shared. No individual deletion signs are evaluated. The network still contains all frames and can reach its width or work budget. An exact aggregate is used in the native tests, but the certificate also accepts a rigorously bounded mean.

## 4. One signed statistic using only shorter products

Here all skip probabilities are the same and $F(z)=\langle v,\prod_{i=m}^1(P_i+zQ_i)v\rangle$. Let $b_j$ be the mean sign over all length-$j$ subchains, with $b_0=1$. We show that there are explicit rational weights $w_0,\ldots,w_L$ with

$$
L=O(m/\log m),\quad \sum_{j=0}^L|w_j|=m^{O(1)},\qquad
\left|s-\sum_{j=0}^L w_j b_j\right|\le e^{-3/2}+1/32.
$$

The right side plus $1/16$ is below $1/3$. Consequently additive error $1/16$ in this **one weighted total** suffices to decide the promised winner. The weights can be negative. This is an asymptotic length guarantee. For very short inputs the implementation may keep the full length.

### Interpolation bound

Choose distinct rational skip rates $r_1,\ldots,r_k$ strictly between zero and one. In this section these index different averages, not positions in a chain. Set

$$
B(z)=\prod_{i=1}^k\frac{r_i-z}{1-r_i z},\qquad
\beta=\prod_i r_i,\qquad
c_i=(1-r_i^2)\prod_{h\ne i}\frac{r_h(1-r_i r_h)}{r_h-r_i}.
$$

On the unit circle $|B(z)|=1$. The rational identity

$$
\frac{B(0)}{B(z)}=1-\sum_i c_i\frac{z}{z-r_i}
$$

follows by matching the simple poles and the value at zero. On that circle $z/(z-r_i)=\sum_{a\ge0}r_i^a z^{-a}$. Multiply by the polynomial $F(z)$ and average around the circle. Only the constant terms survive, giving

$$
\left|s-\sum_i c_i F(r_i)\right|\le\beta
$$

because the integrand on the left side of the rational identity, after multiplication by $F$, has modulus at most $\beta$ everywhere on the circle.

### Length and coefficient cost

Use $k=\max(3,\lceil\log_2 m\rceil)$ and retention probabilities $p_i=1-r_i=3i/(k(k+1))$. Their sum is $3/2$, so $\beta\le e^{-3/2}$. Each average has the binomial expansion

$$
F(r_i)=\sum_{j=0}^m {m\choose j}p_i^j r_i^{m-j} b_j.
$$

Combine these coefficients with $c_i$ to obtain $w_j$. Since $1-r_i r_h\le p_i+p_h$,

$$
|c_i|\le\prod_{h\ne i}\frac{i+h}{|i-h|}
=\tfrac12 {k+i\choose i}{k\choose i}\le 8^k.
$$

Thus $\sum_j|w_j|\le k8^k$, polynomial in $m$. The numerators and denominators of these explicit rational expressions have polynomial bit length.

For $N_i$ binomial with parameters $m,p_i$, the elementary tail estimate $\Pr(N_i>L)\le2^{-L}\mathbb E[2^{N_i}]\le2^{-L}e^{3m/k}$ gives

$$
\sum_{j>L}|w_j|\le k8^k 2^{-L}e^{3m/k}.
$$

Taking $L=O(m/k+k+\log k)$ suffices to make this at most $1/32$. The code uses the actual rational tail after cancellation, removing terms from the high end while their total absolute weight stays within that budget. Since $|b_j|\le1$, this proves the theorem.

### The remaining cost

The theorem need not evaluate any individual $b_j$ to high precision if an aggregate is available. A probabilistic alternative would draw a length with probability $|w_j|/W$ for $W=\sum|w_j|$, choose a uniform subset of that length, and obtain a bounded unbiased sign sample for that subchain. Multiplying by $W\operatorname{sgn}(w_j)$ gives the required expectation and variance at most $W^2$. This is conditional on such a sampler. A decision oracle that works only on promised inputs does not supply it. Polynomial coefficient growth can still be large in practice. Iterating this reduction would also require controlling precision and the total branching across levels.

For a direct check the program uses lines in the plane turning by a fixed angle with rational sine and cosine. In a frame rotating with the line, sum the vectors for each subset size. At step $i$, rotate the previous sums back one step, add the unprojected size-$j$ vector to the projected size-$(j-1)$ vector, and divide by the binomial count only at the end. This computes the means without enumerating subsets. The reference sign is $\cos^m(\theta)\cos(m\theta)$. The low-dimensional recurrence is specific to this check. There is no assumed efficient classical evaluator for arbitrary gate lists.

## 5. Verification

Run `OPENBLAS_NUM_THREADS=1 python collective_influence_checks.py` in this directory. NumPy and SciPy are used for the optional Gram multiplier search. The verifier, thinning calculation and interpolation code use standard-library arithmetic. The checks compare against direct simulation or independent rational recurrences.

| Experiment | Outcome |
| --- | --- |
| 700 native circuits, single average at skip rate 1/4 | 695 finished with default width 14. All five remaining cases finished at width 18. Of 226 promised cases, 225 were certified at the default and all 226 after retry. |
| Nonuniform skip rates | 232 subchains explicitly enumerated in small independent checks of the one-network calculation |
| Earlier 22-test NO and YES circuits | Average signs about 0.427928 and −0.220727. Both decide with radius 1/12 on the averages. The YES run needed width 15 and 6,552,206 elimination units, above the defaults. |
| Repeated three-test pattern | NO certified for 6, 12 and 24 tests using only the identities of repeated projections |
| Rational rotating lines, 1,024 tests | Both promised signs checked. The signed statistic used lengths through 343, with error radius below 0.214 and coefficient one-norm about 83,675. |

These are complementary certificates. The Gram method bounds every completion allowed by the given information. The aggregate methods prove what one particular weighted measurement would determine. If that measurement is expensive, the bound on its required accuracy alone does not remove the computational obstacle.
