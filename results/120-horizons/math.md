# 120 · A distance that depends on the time left

[Design](protocol.md) · [Results](report.md) · [Fit](../../binary/weights120.py) · [Planner](../../binary/scope_beam.py)

## Predictability and the consequences of an action

The [119 timescale diagnostic](../119-counter/math.md) exposed a difference between predicting an average and choosing an action. Grain count is an extreme example. It is conserved exactly under both commands, so a perfect forecast of total mass cannot distinguish them.

Consider a horizon of $h$ steps, including the first action. Let $p_0,p_1$ be the forecast grain probabilities after choosing 0 or 1 first and treating each later command as equally likely. The first step is exact under the inferred routes. Later probabilities come from the [mean-field update](../119-counter/math.md), which drops correlations. Let $y$ be a measured final board's grain indicators and $P_s$ average each aligned, non-overlapping $s$ by $s$ square. Use $s=1,4,12$. There are $n_s=(48/s)^2$ squares. Define

$$
L_s(p,y)=\frac{1}{n_s}\|P_s(p-y)\|_2^2 .
$$

If the actual first command was $b$, the advantage of the correct action is $L_s(p_{1-b},y)-L_s(p_b,y)$. Writing $m=(p_0+p_1)/2$ gives

$$
L_s(p_{1-b},y)-L_s(p_b,y)=
\frac{2}{n_s}\langle P_s(y-m),P_s(p_b-p_{1-b})\rangle.
$$

A shared forecast component can be very predictable and contribute nothing to this difference. Averaging can also remove useful evidence. If the only difference is two grains moving within the same square, the regional difference can vanish.

## Learning how much weight to assign

The fit uses 72 earlier worlds, two first commands and 16 suffixes per world. Each pair of commands shares the same suffix. All 2,304 endpoints per horizon are development examples. They come from just 72 layouts. Replaying them verifies the inferred route tables, the actual endpoint hashes and the earlier density errors.

First estimate $v_s(h)$, the development mean of the correct-action loss. Measure each error in units of its own typical forecast error. This prevents ordinary numerical shrinkage from averaging a region from deciding its weight. For each training endpoint, form the three-vector

$$
z_s = \frac{L_s(p_{1-b},y)-L_s(p_b,y)}{v_s(h)}.
$$

Find a nonnegative vector $a$ by minimizing

$$
\frac{1}{N}\sum_i (1-z_i^\top a)^2+\lambda\|a\|_2^2 .
$$

Let $G$ be the sample mean of $zz^\top$ and $u$ the mean of $z$. Set $\lambda$ to the larger of $10^{-12}$ and $\mathrm{tr}(G)/300$. On any chosen subset $S$ of positive weights, solve $(G_{SS}+\lambda I)a_S=u_S$ with the other entries fixed to zero. Check each of the seven nonempty subsets, reject negative coefficients and compare the feasible objectives including the all-zero vector. This suffices because the optimal point lies on one of these faces and has zero derivative in its positive coordinates. Normalize the winner to sum to one, falling back to cells alone for zero total weight.

The objective asks for a consistently positive advantage. It does not optimize search success directly. With $h$ actions left, the planner ranks a candidate with forecast $p$ by

$$
D_h(p,y)=\sum_s w_s(h)\frac{L_s(p,y)}{v_s(h)} .
$$

For example, in a 32-step problem at the ninth action it uses $h=24$. Both the weights and error scales are interpolated linearly from the stored values. With just one action left it evaluates the two exact children and uses whole-board Hamming distance. The equal mixture sets each $w_s$ to one third. Positive scaling alone preserves the order of a single-scale search.

| Steps left | Cells | 4 × 4 | 12 × 12 |
|---:|---:|---:|---:|
| 2 | 100.00% | 0.00% | 0.00% |
| 4 | 100.00% | 0.00% | 0.00% |
| 8 | 99.40% | 0.60% | 0.00% |
| 16 | 96.47% | 3.53% | 0.00% |
| 24 | 96.67% | 3.33% | 0.00% |
| 32 | 98.21% | 1.79% | 0.00% |

These are shares of **normalized losses**. They give no universal measure of the importance of a cell. In particular, the choices of square grid and alignment are supplied. The fitted distance operates on one model's predictions at multiple spatial scales. There are no separately learned multi-step transition rules.

## Keeping more plans alive early

At depth $t$ a parent generates two children. Each child needs one exact transition followed by $H-t-1$ approximate updates. With $w_t$ parents the total charge is

$$
C_H = 2\sum_{t=0}^{H-1}w_t(H-t).
$$

Early alternatives cost more because they have a longer remaining future to project. At $H=24$, retaining four more parents at each depth 4 through 8 costs $2\cdot4(20+19+18+17+16)=720$ updates. Removing three parents at each depth 9 through 23 frees $2\cdot3(15+\cdots+1)=720$. The wider policy can therefore recover an early alternative and still lose it when the beam contracts.

A change in the number of surviving original prefixes is evidence about search behavior. Only the executed endpoint settles whether a goal was reached, because several sequences could lead to the same board.

## A separate penalty for confident errors

For cell $i$ write $q_i=p_i$ if the goal requires a grain, otherwise $q_i=1-p_i$. The secondary comparison minimizes

$$
-\sum_i\log\!\left(\max(10^{-6},q_i)\right).
$$

Assigning probability 0.01 to a required event costs about 4.61 under log loss and 0.98 under squared error. Assigning 0.0001 costs about 9.21 and 1.00 respectively. Log loss keeps distinguishing increasingly confident mistakes. The floor bounds the influence of one cell. These approximate marginal probabilities omit correlations between cells, so the score does not supply an exact probability for the entire board. This change affects the ordering of partial plans. It leaves the movement predictor and final scoring rule untouched.
