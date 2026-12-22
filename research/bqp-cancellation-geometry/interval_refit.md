# How much scalar information is enough?

[Earlier gate selection](gate_scores.md) · [Interval solver and local rule](interval_refit.py) · [Checks](interval_refit_checks.py) · [Run log](interval_refit_checks.log)

**Follow-up.** [Collective influence](collective_influence.md) bounds joint completions and derives a decision rule from a single average over shorter chains.

There are two results for orthogonal projection chains.

1. **Refitting with missing entries.** After selecting a direction from a completed fit, the next fit preserves the guaranteed decrease even if every new diagonal projection overlap is left at its full feasible range. This assumes the mixed overlaps with earlier directions are known. The native solver can decide the promise with those diagonal entries still open.
2. **Continuing with approximate measurements.** A separate local update works on any trial path. Two intervals per step, of inverse-polynomial width, suffice to guarantee progress until a coarse terminal readout suffices. This rule needs no matrix inverse. Its cost guarantee is conditional on obtaining the intervals.

Both use the [private-mask reduction](projection_influence.md), including [virtual selector bits](joint_turns.md). Neither proves that the necessary scalar bounds can always be obtained cheaply.

## 1. The objective and the decision

Use $x_0=v$ with $\|v\|=1$, $x_i=P_i x_{i-1}$, $Q_i=I-P_i$, and $m\ge1$. Before the final output complement the sign is $\mu=\langle v,x_m\rangle=1-2p$. NO requires $\mu\ge1/3$ and YES requires $\mu\le-1/3$. Given any path $z_0=v,z_1,\ldots,z_m$, define

$$
M_i=\|Q_i z_i\|^2,\qquad D_i=\|P_i(z_i-z_{i-1})\|^2,\qquad
J=\sum_i(M_i+mD_i).
$$

The [path inequality](projection_rounds.md) gives $|\mu-\langle v,z_m\rangle|\le\sqrt{2J}$. For an unconditional probability interval the code bounds the sign, applies the complement if needed and converts to probability. Exclusion of just one promised side is a decision under the promise.

## 2. A whole interval for one uncomputed overlap

Let $B$ be the existing basis and $y$ the new direction, which need not be normalized or orthogonal to $B$. For each distinct projection $P$ write

$$
G=[B,y]^T[B,y]=\begin{pmatrix}G_0&g\\g^T&d\end{pmatrix},\qquad
H=[B,y]^TP[B,y]=\begin{pmatrix}A&h\\h^T&t\end{pmatrix}.
$$

Assume all entries except $t=\langle y,Py\rangle$ are known. The two inequalities $H\succeq0$ and $G-H\succeq0$ give

$$
\ell=h^TA^+h\ \le\ t\ \le\ d-(g-h)^T(G_0-A)^+(g-h)=u.
$$

Indeed complete the square in each block quadratic form. For singular blocks the known mixed columns are in their ranges since the real projections exist. Any solution of the range equations gives the same quadratic value. The implementation uses rational elimination with zero free variables. The bounds are sharp for these two matrix inequalities. The gates can impose additional restrictions.

A previous column $b$ with $\langle b,Pb\rangle=\|b\|^2$ satisfies $Pb=b$, so its mixed entry is $\langle b,y\rangle$. A zero diagonal forces $Pb=0$. Both cases avoid an extra contraction. For the generating projection $P_j$ of $y=P_j Bw$, the whole new row is already known from $G$. A zero-width diagonal interval requires no query either.

## 3. Preserve progress before resolving any new diagonal

Let $H_i^-$ and $H_i^+$ set the last diagonal to its lower and upper bounds. Both are between zero and $G$ in positive semidefinite order. With $z_i=[B,y]c_i$ and $\Delta_i=c_i-c_{i-1}$, minimize

$$
J^+=\sum_i c_i^T(G-H_i^-)c_i+m\sum_i\Delta_i^T H_i^+\Delta_i .
$$

For every allowed choice of the missing numbers $J\le J^+$. The difference is a sum of nonnegative multiples of the last-coordinate squares $c_{i,r}^2$ and $\Delta_{i,r}^2$. The [block solver](projection_rounds.py) uses $H_i^+$ and adds a penalty $(u_i-\ell_i)c_{i,r}^2$ per step. A positive definite system follows from the true variation objective being positive definite.

**Descent theorem.** Suppose the preceding fit is exact on $B$ with cost $J_0$. Let $d_*$ be the normalized component of $y$ outside the old space, with certified score at least $S$ from the [selection theorem](gate_scores.md). Then

$$
\min J^+\le J_0-\frac{S}{1+4m}.
$$

At the old path the extra terms are zero and their first derivatives vanish. Thus $J^+$ agrees with the true objective to first order there. For a variation $h_i$ of the physical vectors starting at zero, the quadratic part of $J^+$ is bounded by $\sum_i\|h_i\|^2+m\sum_i\|h_i-h_{i-1}\|^2\le(1+4m)\sum_i\|h_i\|^2$. This uses $0\preceq G-H_i^-\preceq G$ and $0\preceq H_i^+\preceq G$. If $g_i$ is the old half-gradient, substitute $h_i=-d_*\langle d_*,g_i\rangle/(1+4m)$ and use the score bound. The solver checks this inequality at every new rank, including its first refit with every free diagonal open.

**A sharper readout.** The [terminal response inequality](path_selection.md) still holds with $J^+$ and the response computed from its modified block matrix. To see this, append the square roots of the extra penalty terms, with their linear signs, to the true defect stack. Append zeros to its backward witness. The pairing and the backward norm stay the same. Stationarity of the augmented least-squares problem gives exactly the required orthogonality. The code keeps the augmented cost for that inequality.

For the plain $\sqrt{2J}$ test we can do better on the fitted path. For all occurrences of the same projection, put $a=\sum c_{i,r}^2$ and $b=m\sum\Delta_{i,r}^2$. Its actual excess charge is $(t-\ell)a+(u-t)b$, at least $(u-\ell)\min(a,b)$. Subtract this guaranteed saving before using the plain test. Refinement tries the largest potential reduction $(u-\ell)\max(a,b)$ first. A blocked diagonal can stay open while the solver tries another one.

**Cost choices.** Before using a long recipe, the solver can try a shorter projected column. It accepts the substitute only after verifying exact equality in Cauchy–Schwarz for the two nonzero components outside the old span. This proves they enlarge the span identically. The frame length is a cost heuristic. The comparison query is charged. Mixed overlaps are contracted in the transposed order, which preserves their scalar value and can change elimination width. The timings and counts below reflect all these choices.

The native program resolves remaining free diagonals before using the earlier exact selection theorem again. An unresolved mixed entry or an exhausted budget can still stop this program. The next result gives a different way to continue from an approximate path when local scalar bounds are available.

## 4. Repeated progress from interval data alone

This theorem uses **any** current path. Let $M_i^-,M_i^+$ and $D_i^-,D_i^+$ be nonnegative lower and upper bounds. Write $\bar J=\sum_i(M_i^++mD_i^+)$. The following widths suffice, with no statistical or independence assumption.

$$
M_i^+-M_i^-\le\frac1{512m},\qquad
D_i^+-D_i^-\le\frac1{512m^3}.
$$

If $\bar J\le1/32$, the sign error is at most $1/4$. A terminal interval for $\langle v,z_m\rangle$ of width at most $1/12$ now suffices, since enlarging by $1/4$ on each side gives total width at most $7/12<2/3$.

Otherwise, set $D_{m+1}^+=0$ and calculate

$$
r_i=M_i^-+m^2(D_i^--D_{i+1}^+),\qquad U_i=M_i^++m^2D_i^+.
$$

Among positive $r_i$, maximize $r_i^2/U_i$. Take the largest power of two $\eta\le r_i/(4mU_i)$. Change just one position by

$$
z_i\ \leftarrow\ z_i-\eta L_i,\qquad
L_i=Q_i z_i+mP_i(z_i-z_{i-1}).
$$

**Local proof.** The half-gradient at this position is $L_i-mP_{i+1}(z_{i+1}-z_i)$ with the last term absent at $m$. Orthogonality gives $\|L_i\|^2=M_i+m^2D_i\le U_i$. The inequality $2\langle L,L-R\rangle\ge\|L\|^2-\|R\|^2$ thus bounds the first-order improvement below by $\eta r_i$. The curvature in one position is at most $2m$ because $Q_i+mP_i\preceq mI$ and the next term contributes at most another $mI$. Consequently

$$
J-J_{\rm new}\ge\eta r_i-2m\eta^2U_i\ge\frac{r_i^2}{16mU_i}.
$$

Any positive margin certifies this step, even for wider intervals.

**Why there must be a large margin.** Multiply each $r_i$ by $w_i=1+i/m$. If all lower endpoints in the formula were replaced by upper endpoints, the weighted sum would be at least $\bar J$. Indeed the coefficient of $D_i^+$ for $i>1$ telescopes to $m^2(w_i-w_{i-1})=m$ and the first coefficient is even larger. The uncertainty reduces this sum by at most

$$
\sum_i w_i\big[(M_i^+-M_i^-)+m^2(D_i^+-D_i^-)\big]\le 1/128.
$$

When $\bar J>1/32$, the sum of positive weighted margins exceeds $\bar J/2$. This also holds under the weaker condition that the displayed total uncertainty is less than $\bar J/2$. Let $T$ be the maximum positive $r_i^2/U_i$. Then

$$
\bar J/2 < \sum_{r_i>0}w_i r_i
\le 2\sqrt{T}\sum_i\sqrt{U_i}
\le 2m\sqrt{T\bar J}.
$$

Hence $T\ge\bar J/(16m^2)$, giving the guaranteed progress

$$
\boxed{J-J_{\rm new}\ge\frac{\bar J}{256m^3}\ge\frac{J}{256m^3}.}
$$

The true cost decreases even if independently supplied interval endpoints fluctuate. Starting at $z_i=0$ for $i>0$ gives $J\le m$. The width assumptions imply $\bar J-J\le1/256$. Once $J\le1/64$ the readout condition holds. Thus $O(m^3\log(2m))$ updates suffice with the specified bounds. The step sizes have polynomial descriptions since $U_i\le m\bar J$ and $r_i^2/U_i\ge\bar J/(16m^2)$ bound $r_i/U_i$ below by an inverse polynomial. Each update can be stored by pointing to the two earlier vector recipes and the indicated gate test.

The function `coarse_step` returns a one-based update position, a dyadic step and a certified drop, or requests refinement or terminal readout. It can also accept a terminal interval directly. The tests supply deliberately widened intervals from independent small-vector calculations. This interface is separate from the native refit solver. It does not provide a general algorithm for generating the input bounds.

## 5. What this does and does not buy

For the local rule it suffices to enclose four aggregate scalars per step. Expand $M_i$ as $\langle z_i,z_i\rangle-\langle z_i,P_i z_i\rangle$ and $D_i$ as a sum of two diagonal projected overlaps minus twice a mixed one. Width $1/(2048m^3)$ for each scalar suffices by interval arithmetic, with lower endpoints clipped to zero for squared norms. These are tolerances on aggregate quantities. They do not transfer unchanged to coefficients in an ill-conditioned expansion.

There is a reason to avoid a requirement to estimate **every** requested number. Run an arbitrary source circuit with output-one probability $p$. Compute the conjunction of its output and a fresh fair bit on a clean flag, then apply one private-mask tap to that flag. The outer probability is $p/4$, always on the NO side. At the zero trial path with one test, $D_1=\langle v,P_1v\rangle=1-p/2$. For source NO this is at least $5/6$, and for source YES at most $2/3$. Even width strictly below $1/6$ separates the source cases. A universal cheap estimator at our sufficient tolerance would already decide the source problem. This reduction leaves room for methods that skip such a measurement.

## 6. Reproduction

Run `python interval_refit_checks.py` in this directory. The defaults match the previous scalar solver at rank eight, elimination width 14 and five million charged units. Work counts measure factor elimination, not elapsed time or all rational arithmetic.

| Case | Outcome |
| --- | --- |
| 700 native circuits | All 7,034 fit intervals contained the reference probability. All 226 promised cases were decided correctly, 132 with diagonal entries still open. |
| Archived NO | 32 scalar queries, 556,476 units, width 10, one diagonal open |
| Archived YES | 51 queries, 3,005,390 units, width 14, five diagonals open. Probability in $[0.6753,0.7126]$ rounded outward. |
| Earlier YES run with raised caps | 96 queries, 30,389,064 units, width 15. The earlier defaults stopped at rank one. |
| Deliberately blocked diagonal | With width six, one contraction failed. A different query reduced the upper probability below 0.661, enough to exclude YES. |
| Coarse updates | 216 one-step descent checks with endpoint or grid uncertainty, then three repeated runs reaching readout in 51, 64 and 88 moves |

Nine off-promise runs reached a resource limit. Finite tests check implementation and enclosure. The universal result concerns the precision sufficient to make progress, conditional on access to the intervals. The computational gap is how to avoid expensive queries or bound their combined effect when the scalar networks are wide.
