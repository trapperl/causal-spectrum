# One rule for a family of motions

[Batch results](BATCH-RESULTS.md) · [Original experiment](../results/030-identity-check/report.md) · [Recovered coefficients](batch-results/family.json) · [Arm measurements](batch-results/arm-drift.json)

The exploratory follow-up to 030 recovered a quadratic that stays constant across a step of motion. The **same formula** works for an entire family of systems. It also predicts a useful correction to the usual small-angle energy expression for the simulated arm in 028.

## What came from the data

The original learner proposed candidates from noisy trajectories and used separate noiseless trajectories to choose a quadratic for each system. A separate checker had access to the exact equation of motion and verified 2,037 of the 2,048 proposals by polynomial substitution. Some systems recurred. There were 1,135 distinct maps, of which 1,127 had at least one certified proposal.

For the follow-up, [the search](lift_invariants.py) receives both the certified coefficients and the **known rational map entries**. The map has the form

$$
T(x,y)=(x+By+C,\;Dx+Ey+F),\qquad E=1+BD.
$$

We fix the arbitrary scale of each certified quadratic by setting its $x^2$ coefficient to $D$. Both values used to normalize the law are nonzero on this benchmark. The search can use a constant, five map entries and all pairwise products including squares. Each of the five output coefficients gets at most three terms. Least squares suggests weights, which are rounded to rationals with denominators at most 48. A candidate has to reproduce every training coefficient exactly.

The fit used 728 distinct certified maps in the first eight blocks. After excluding every map seen in that fit, **399 of 399** distinct certified maps in the remaining blocks matched, coefficient by coefficient. That denominator conditions on successful certification. The formula found was

$$
\boxed{H(x,y)=Dx^2+BDxy-By^2+(2F-CD)x+(BF-C-CE)y.}
$$

This recovers structure within a supplied mathematical vocabulary. The normalization, search space and choice to fit one rule across systems were supplied by the researchers. This is a post-run analysis without a historical novelty claim.

## Why the formula works

**Exact computational check.** Substitute $E=1+BD$ into $H(T(x,y))-H(x,y)$. Each map entry has degree at most one in each of $B,C,D,F$. Each fitted coefficient uses at most two factors and each quadratic term contributes at most two further factors. The difference therefore has degree at most four in each parameter and at most two in each state coordinate.

The verifier evaluated all $5^4 \times 3^2=5{,}625$ points of the Cartesian product of $-2,-1,0,1,2$ in each parameter and $-1,0,1$ in each coordinate. Every value was zero in rational arithmetic. A polynomial of degree at most four vanishing at five distinct points is identically zero. Apply that argument one variable at a time, using three points for degree two in the state variables. This proves the identity for all real parameters in this family, including values outside the simulation. For $D\ne0$ the quadratic is nonconstant. Degenerate cases can give a trivial identity.

**Geometric interpretation derived after the fit.** Write $z=(x,y)^T$, $Tz=Lz+t$ and $t=(C,F)^T$. Write $\det(u,v)$ for the determinant with columns $u,v$. Expanding the recovered formula gives

$$
H(z)=\det(z-t,Tz).
$$

This is twice the signed area of the triangle with vertices $0,z-t,Tz$. The linear part here has determinant $E-BD=1$. In fact, for **any** planar affine map with $\det L=1$, the determinant expression obeys

$$
\begin{aligned}
H(Tz) &= \det(Lz,L(Tz)+t) \\
      &= \det(z,Tz)+\det(Lz,t) \\
      &= \det(z,Tz)+\det(Tz,t) \\
      &= H(z).
\end{aligned}
$$

The data search found the five coefficients above. The determinant argument explains the result and extends it to maps outside the training family.

## Transfer to an arm

In the [arm simulator](batch_arm.py), take velocity $v$ as $x$, angle $q$ as $y$, time step $h=0.02$ seconds and restoring coefficient $b$. With no applied torque or drag and $\sin q$ replaced by $q$, the update is

$$
v'=v-hbq,\qquad q'=q+hv'.
$$

Set $B=-hb$, $D=h$, $C=F=0$ in the recovered formula. Dividing by $h$ gives

$$
K=v^2+bq^2-hbvq.
$$

The mixed term corrects for updating velocity **before** angle. Conservation is exact for this discrete linear update. Ordinary continuous-time energy, scaled to $v^2+bq^2$, can oscillate along the same numerical trajectory.

[The transfer check](crosscheck_arm.py) used a fresh seed (3650000) and 512 simulated arms. Release each from rest at the indicated angle for 250 unforced steps. For each arm compute $\max_j |K_j/K_0-1|$ using the simulated states, then take the median across arms. The fitted column estimates $b$ from a separate noisy 32-step probe of that arm. The other two columns use the true $b$.

| Dynamics | Ordinary quadratic | Recovered rule | Recovered rule with fitted $b$ |
|---|---:|---:|---:|
| Linear, 0.1 rad | 5.028% | < $10^{-11}$% | 0.275% |
| Sine, 0.1 rad | 4.961% | 0.084% | 0.296% |
| Sine, 0.9 rad | 9.906% | 6.597% | 6.589% |

These are deviations from the initial value, measured on the same trajectories. The table tests a discrete motion diagnostic. It does not establish a gain in control accuracy, and the first column is the small-angle approximation even for large swings.

### What changes with friction?

For the linearized, unforced arm with drag coefficient $c$, write $r=1-hc$. Now $v'=rv-hbq$ and the update matrix $L$ has determinant $r$. For a linear map the identity $\det(Lz,L^2z)=r\det(z,Lz)$ gives a **decay** rule. By expanding $\det(z,Lz)/h$ we obtain

$$
K_c=rv^2+(c-hb)vq+bq^2,\qquad K_c(z_j)=r^j K_c(z_0).
$$

This extension was derived analytically. The simulated values have $0<r<1$. For the linear damped arm, testing the original constant rule gave **96.06%** median maximum departure. Testing the new prediction using the known $b,c$ gave a median $\max_j |K_c(z_j)/K_c(z_0)-r^j|$ below $10^{-11}$%. With the actual sine force and an initial angle of 0.1 rad it was **0.064%**. The correction accounts for a particular integrator and idealized drag. Actuation, contacts, noisy state readout and multi-joint motion still need their own tests.

## Reproduce

From the repository root, with the dependencies for [the batches](BATCHES.md) installed, compare the first two outputs with the JSON linked above. Tiny numerical differences in the arm replay are expected across systems.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python binary/lift_invariants.py
python binary/crosscheck_arm.py
python -m unittest discover -s binary -p 'test_lift_invariants.py' -v
python -m unittest discover -s binary -p 'test_crosscheck_arm.py' -v
~~~
