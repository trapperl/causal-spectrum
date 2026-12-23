# 044 · Can one motor balance a double inverted pendulum?

[Controller and simulator](trio_balance.py) · [Checks](test_trio_balance.py) · [Two-link calibration in 038](TRIO-ARM.md)

The task is to keep **both links upright for four seconds** using only shoulder torque. The elbow is passive. The simulator places the pendulum close to vertical after calibration. Swing-up, contact, actuator delay and physical hardware are outside this test.

## Questions fixed before the scored run

1. With an unchanged payload, can a controller calibrated from observations keep the pendulum balanced and settle near upright? Require the learned controller to beat nominal, swapped and passive on **same_clean**.
2. Does it recover from a surprise push? Apply the same comparisons to **same_kick**, including falls before the kick in the denominator.
3. Does calibration transfer to an altered payload? Test **changed_clean** and **changed_kick** separately against the same controls. A significant loss against nominal is evidence that reusing the old fit can hurt. Report the true-parameter controller in every case.

Use paired differences over 16 independent blocks. An improvement above twice its paired standard error supports a comparison. A difference below negative two errors is adverse. Otherwise it is inconclusive. Report comparisons individually without multiplicity correction. Development bases 5400000–5499999 are separate from scored runs.

## A vertical version of the two-link arm

Keep the 0.4 and 0.3 m rods with masses 1 and 0.65 kg, point payload $p$, viscous drags $f,g$, nonlinear inertia and velocity terms from [038](TRIO-ARM.md). The state is $(q,r,v,w)$, where $q$ is the shoulder angle from straight up and $r$ is the relative elbow angle. The two absolute angles are $q$ and $q+r$. Positive angles point right from upright.

The shoulder receives torque $u$, and the elbow receives zero motor torque. Before solving for accelerations, add gravitational torque to the right-hand side of the 038 equations. With $G_2=9.81(0.3)(0.325+p)\sin(q+r)$, the gravity vector is

$$
G(q,r)=\begin{bmatrix}
9.81(0.4)(1.15+p)\sin q+G_2\\
G_2
\end{bmatrix}.
$$

This torque points away from upright at small positive angles. Evaluate forces at the current state, update velocity and then position using a 0.02 s step. The [tests](test_trio_balance.py) independently check the potential energy gradient, passive elbow, linearization and local closed-loop dynamics.

## What is learned

Independently draw the payload in 0.05–0.85 kg, shoulder drag in 0.10–0.46 and elbow drag in 0.04–0.16 N·m·s/rad. Calibrate for 1.6 seconds from the known hanging equilibrium $(\pi,0,0,0)$. Each shoulder command in $(2,-2,1,-2,0,2,-1,2,0,-2)$ N·m lasts eight ticks. Independent Gaussian noise has standard deviation 0.002 rad on each angle and 0.02 rad/s on each angular rate throughout calibration and active control.

Use the integrated inverse dynamics of 038 with gravity subtracted from the required motor torques. Divide cumulative shoulder and elbow impulses by 0.01 and 0.004. The ridge penalty around $(0.45,0.28,0.10)$ has diagonal weights $(16,64,400)$. Clip estimates to $[0.02,1]$, $[0.01,0.6]$ and $[0.005,0.25]$. The model learns three parameters within a specified mechanical family. The control objective, feedback algorithm and upright pose are supplied.

## One decision every 20 ms

For each estimated arm, linearize the discrete simulator at the upright equilibrium to obtain $x'=Ax+Bu$. Use a receding horizon of 120 ticks. The state penalty is

$$
x^T Q x=30(q^2+(q+r)^2)+0.4(v^2+(v+w)^2).
$$

Use $R=0.02$ for torque squared. Initialize $P=Q$ and apply 119 backward Riccati steps

$$
P\leftarrow Q + A^T\left(P-PB(R+B^TPB)^{-1}B^TP\right)A.
$$

At every tick evaluate 41 torques from −5 to 5 N·m in steps of 0.25. Choose the candidate minimizing

$$
(A\hat x+Bu)^T P(A\hat x+Bu)+Ru^2.
$$

Here $\hat x$ is the noisy current measurement. The cost to go assumes unconstrained future inputs. Only the next torque is applied, with the limit enforced at every decision. The simulator remains nonlinear. For $L^TL=P$, compare $(LBu,\sqrt R u)$ to $(-LA\hat x,0)$ with the shared integer squared-distance ranker. Divide both vectors by the same per-trial factor if a component exceeds 800 in magnitude, then round to units of 1/4096. The export includes the first learned parameter vector and cost factors $LA,LB$. Calls for discarded trials preserve the fixed cost count.

**Learned** uses the noisy fit. **Nominal** uses the fixed prior. **Swapped** receives the preceding trial's fit, wrapping around the block. **Oracle** knows the evaluation parameters. All four use the same noisy feedback, horizon, torque menu and ranking. **Passive** uses zero torque throughout. The nonlinear simulation, limited torque and sensor noise can defeat even the oracle.

## Blind perturbations and outcomes

Within each block balance the four combinations of unchanged or altered payload and clean or disturbed motion. In altered cases change the payload **after calibration and before release**. Add 0.25 kg when the original payload is at most 0.45 kg, otherwise subtract 0.25 kg. The changed distribution is more concentrated around nominal payload. A strong nominal result on this split is meaningful for this particular change distribution. The controller receives no change flag.

At release independently draw both absolute angles uniformly within ±0.05 rad, and both joint rates within ±0.12 rad/s. At 2 seconds disturbed trials receive a signed velocity impulse on each joint. Both magnitudes are uniform from 0.20 to 0.55 rad/s with independent signs. Controllers observe the resulting noisy state before choosing the next torque. All policies share the same arm, initial state, noise sequence and disturbance. There is no retry.

| Score | Definition | Denominator per 128 trials |
|---|---|---:|
| first_half | Both absolute angles stay within 0.35 rad through two seconds | 128 |
| balance | Both stay within 0.35 rad at every sample for four seconds | 128 |
| settle | Balance plus both within 0.08 rad at all 50 samples in the last second | 128 |
| clean, recovery | Settle on clean or disturbed trials respectively | 64 each |
| same_clean, same_kick | Settle in each unchanged-payload subgroup | 32 each |
| changed_clean, changed_kick | Settle in each changed-payload subgroup | 32 each |

Settling tests an angle band and does not impose a separate speed threshold. The first excessive tilt ends that trial. Replay holds the failure pose and records zero subsequent torque. No late return to the band can erase a fall.
