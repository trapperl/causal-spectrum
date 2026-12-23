# 035–037 · Discovering decay and testing its limits

[Code](trio_math.py) · [Checks](test_trio_math.py) · [Earlier family proof](FAMILY.md) · [029 and 030](BATCH-MATH.md)

Can a learner estimate the decay rate of an unfamiliar process, find a polynomial in nonlinear coordinates and deliberately test a law outside the region where it learned it?

Each score counts one decision per simulated system. All alternatives share a system, observations and evaluation paths. Treat the 16 independent blocks as statistical units. A gain over a control requires a mean difference greater than two paired standard errors. A difference below minus two errors is adverse. Other comparisons are inconclusive. These exploratory tests use no correction for multiple comparisons. Development used seeds in 5100000–5199999.

| Study | Evidence required | Separate challenge |
|---|---|---|
| 035 | Joint gains over assuming conservation and over omitting the cross term | Compare separately against the determinant rule derived from 030. |
| 036 | At least 80% exact proofs, joint gains over a smaller search and a quadratic basis, and rejection of every edited rate on certified examples | Return all proposals so the proof check can run without fitting. |
| 037 | Joint gains over uniform and passive probes, retaining at least 95% of valid laws | Test a gain over maximizing predicted motion. |

## How 035 and 036 search

For a proposed multiplier $r$, form a row for every observed transition by taking the difference $\phi(z')-r\phi(z)$. The unit eigenvector of the resulting Gram matrix with the smallest eigenvalue minimizes the sum of squared differences in that direction. This adapts the lifted-coordinate search from 029. Normalize each candidate by dividing by its signed largest coefficient. On independent selection pairs, compute the decay error in units of the root mean square starting value of the candidate. Multiply errors by 16, clip to ±100 and minimize quantized squared error. A starting RMS at or below $10^{-9}$ incurs the worst score. Ties favor the earlier proposal. The learner sees the basis, multiplier grid and observations. It has no access to simulator parameters.

## 035 · Unknown decay in shifted motion

The simulator draws a decay multiplier $r$ uniformly in [0.80, 0.99], phase $\theta$ in [0.55, 1.35], stretch $s$ in [1.1, 2] and orientation $\psi$ in [0, π]. Write $R$ for planar rotation and $S=\mathrm{diag}(s,1)$. Motion around a random center $c$ in the square $[-0.5,0.5]^2$ is

$$
z'=c+L(z-c),\qquad L=\sqrt{r}R_\psi S R_\theta S^{-1}R_\psi^T.
$$

Take 80 training pairs and 80 fresh selection pairs starting uniformly in $[-1,1]^2$. Add independent Gaussian noise of standard deviation 0.004 to all measured coordinates.

**Learned** uses $x^2,xy,y^2,x,y$ and multipliers 0.780 to 1.000 in increments of 0.002. Center each lifted column separately across the starting and ending ensembles, removing any additive constant in the fitted equation. **Constant** fixes the rate at 1. **Axis** drops $xy$ but searches all rates. **Determinant** estimates an affine map by least squares on training pairs, then computes its fixed point, multiplier and quadratic using the geometric result from 030. For any such map,

$$
H(z)=\det(z-c,L(z-c)),\qquad H(z')=\det(L)H(z).
$$

The determinant formula is supplied only to that baseline and the scorer. The latter uses true parameters. No estimator needs to infer the arbitrary additive constant for the contrast test below.

- **Transfer** uses 16 fresh noiseless trajectories. At every step subtract the mean of the estimated quadratic across trajectories. Over steps 1–24, require RMS deviation from the starting contrasts times the predicted multiplier to the corresponding power at most 3% of the starting RMS.
- **Rate** requires absolute multiplier error at most 0.005.
- **Shape** requires absolute cosine at least 0.995 against the five nonconstant coefficients of the exact law.
- **Joint** requires all three. These numerical checks do not prove an identity.

## 036 · Quartic decay in nonlinear coordinates

The simulator hides linear motion by a reversible nonlinear change of coordinates

$$
(u',v')^T=\frac1{12}\begin{pmatrix}p&q\\s&t\end{pmatrix}(u,v)^T,\qquad (x,y)=(u,v-ku^2/2).
$$

Draw integer tuples uniformly from $8\le p,t\le11$, $-7\le q\le-3$, $3\le s\le7$ with $104\le pt-qs\le142$. Choose $k$ uniformly from $-2,-1,1,2$. The learner sees only the transformed pairs, 128 for fitting with independent Gaussian coordinate noise of standard deviation 0.0001 and 64 noiseless pairs for selection. Each hidden initial point is uniform in $[-1,1]^2$. The map family is finite and can recur. Count successful proposals per system.

**Quartic** searches all 12 monomials of total degree two to four, with candidate multipliers $j/144$ for $104\le j\le142$. After selecting a multiplier, multiply its normalized vector by 1 through 64 and round to integer proposals. Rank these proposals on the same selection pairs. **Small** considers just the first eight integer scales at that same fitted multiplier. **Quadratic** independently searches the same rates with only degree two and 64 integer scales. All searches reuse one validation set. The exact identity test supplies independent evidence. Neither the inverse transformation nor determinant coefficients are supplied to any proposer.

**Proved** requires a nonzero polynomial $P$ and exact identity $P(x',y')=jP(x,y)/144$. **Rate** scores $j=pt-qs$. **Reject** requires failure of the identity after replacing $j$ by $j+1$, even when the original proposal failed. **Joint** requires proof and rejection on the same example. Compare joint with proved to detect any certified example whose edited rate also passed.

### Checking every proposal cheaply

Substitute the displayed coordinate change into the identity. Each observed coordinate before and after a step has degree at most two in $u,v$, so the resulting polynomial has degree at most eight in each variable. Evaluate it at all pairs in the Cartesian square of integers from −4 through 4, stopping at the first nonzero value. Clear denominators with $144\cdot288^4$ and use Python integers. Nine roots in each variable suffice by applying the univariate root bound twice. The coordinate change is invertible on the plane, so the identity holds for every observed state when certified.

Each summary row contains the primary multiplier numerator, 12 quartic coefficients, 12 small-search coefficients, the quadratic multiplier numerator and three quadratic coefficients. Within a degree the power of $y$ increases from zero. The verifier regenerates the maps from the block base, checks the integer proposals and the edited rates and reconstructs every score. This covers the full ledger without replaying the search. Exact proof concerns the specified simulator map. Recovery within a supplied vocabulary carries no claim of historical novelty.

## 037 · Actively testing the limits of a law

Use the same linear family as 035 with center zero. A hidden twin additionally clips the projection after each step to [−0.80, 0.80] along an unknown axis uniformly oriented in [0, π]. Training uses 64 pairs from $[-0.18,0.18]^2$ with independent Gaussian coordinate noise of standard deviation 0.0005. The bound on stretch ensures no stop can be reached in those training steps. Both twins yield the very same data. Fit a linear map by least squares through the origin, then use its determinant rule from 035 with the quadratic trace scaled to two.

There are 24 release directions equally spaced over a half-circle because the dynamics are odd. Each active trial releases at radius 0.72. **Energy** maximizes the fitted quadratic there. **Motion** maximizes total squared predicted displacement from the origin over the next eight steps. **Uniform** chooses a direction at random. **Passive** uses the same random direction at one fifth the radius. It controls for staying near the training region. All methods get one trial, the same horizon and shared fresh sensor noise at the training scale.

Reject the law if the largest deviation from the initial measured quadratic times the predicted decay over eight steps exceeds 5% of the absolute initial value, floored at $10^{-8}$. **Detect** counts rejecting the clipped twin, **retain** counts accepting the unclipped twin, and **joint** requires both. **Expose** counts actually crossing the clipping threshold in the changed system. The hidden direction is unavailable to the planner. A single trial can miss the stop entirely. A high joint score here would support a useful diagnostic for this simulated family only.
