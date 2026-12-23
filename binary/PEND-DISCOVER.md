# 051–053 · Learning one-motor pendulum dynamics from observations

[Implementation](pend_discover.py) · [Independent checks](test_pend_discover.py) · [Original balance benchmark](TRIO-BALANCE.md) · [Gravity readouts](pend_gravity.py)

**How much physics do we have to supply?** The original 044 learner knew the equations and calibrated three coefficients. Here the learners get noisy state histories and the applied motor commands. They receive different mathematical tools.

| Study | What is provided | What must be inferred |
|---|---|---|
| 051 | A dictionary with trigonometric terms, products and distractors, a family of rational denominators, sample period and velocity channels | A sparse pair of nonlinear acceleration laws with an unknown shared denominator |
| 052 | A local linear state transition hypothesis, the goal and a feedback optimizer | All 20 entries of the transition and motor response near upright |
| 053 | A transition fitted in 052's manner on the original geometry and 32 short trials with unfamiliar lengths | How to adjust that model and control the new mechanism |

These studies are independent. No 051 formula feeds 052. Each 053 system has its own fresh source fit. The simulator supplies resets, a calibrated four-channel state and a known equilibrium. All three studies start from scratch on each system. Only the evaluator and explicitly privileged controls get simulated parameters or equations. No learner invents its own sensors, cost function, search vocabulary or feedback algorithm.

## Decisions fixed before the scored runs

Use 16 independent blocks of 128 systems. Controls within each block share the same trials. Differences are in success rates, paired by block. A gain above twice the standard error supports the comparison. A loss greater than twice the error is adverse. Otherwise the comparison is inconclusive. The tests are exploratory with no correction for multiple comparisons. Development uses bases 6300000–6399999.

- **051** requires gains for sparse over direct and cubic on each of forecast, folded and motor, at least 80% exact numerator support and at least 90% denominator recovery. Compare sparse with dense and the privileged support control separately. Report weaker components even when the total acceleration forecast passes.
- **052** requires learned to beat nominal, swapped and passive on settle. Test clean and recovery separately. Compare learned against kinematic and oracle, and report ideal local stability alongside the actual control outcome. The separate gravity study asks what information these transitions carry.
- **053** requires adapted to beat source and swapped on settle. A distinct claim that prior knowledge helps requires a gain over the target-only fit. Report results separately by longer or shorter links and by disturbance. The oracle uses the true new geometry.

## Simulator and observation boundary

The [044 simulator](trio_balance.py) has a single shoulder motor and a passive elbow. States are the shoulder angle $q$ from upward vertical, relative elbow angle $r$, and their rates $v,w$. Inputs $u$ are shoulder torques. The period is 0.02 s. Rods are 0.4 m and 0.3 m with masses of 1 kg and 0.65 kg. Gravity is 9.81 m/s² in the control trials. Each system draws independent uniform payload $p$ in 0.05–0.85 kg and joint drags $f,g$ in 0.10–0.46 and 0.04–0.16 N·m·s/rad. Measurement errors are independent zero-mean Gaussians with standard deviations 0.002 rad and 0.02 rad/s on each angle and rate respectively.

For rod lengths $a,b$, define $A=a^2(1/3+0.65+p)$, $D=b^2(0.65/3+p)$, $h=ab(0.325+p)$ and $k=h\cos r$. The simulator computes

$$
\begin{aligned}
T &= 9.81 b(0.325+p)\sin(q+r)-gw-hv^2\sin r,\\
S &= u+9.81a(1.15+p)\sin q+9.81b(0.325+p)\sin(q+r)-fv+hw(2v+w)\sin r,\\
\dot v &= [DS-(D+k)T]/(AD-k^2),\\
\dot w &= [(A+D+2k)T-(D+k)S]/(AD-k^2).
\end{aligned}
$$

Update rates first, then angles. [Tests](test_pend_discover.py) verify agreement with 044 at the original lengths, including the local Jacobian, and separately compare the varied-length Jacobian with finite differences. The above equations generate observations and establish scoring truth. The functions that fit unprivileged models take no simulator arguments.

## 051 · What terms does the learner recover?

Collect 512 independent one-step transitions for fitting and 128 for selection per system. Start states and commands are independently uniform in symmetric intervals with half-widths $(\pi,2.3,3,3,3)$ for $(q,r,v,w,u)$. Add noise to the states before and after the transition. Use the observed rate differences divided by the period as the two acceleration targets. This assumes arbitrary reset access. The exact initial conditions do not enter the fit.

Each candidate models both accelerations as

$$
\hat y = \frac{\phi(q,r,v,w,u)W}{1+c^T(\cos^2 q,\cos^2 r,\cos^2(q+r))}.
$$

The 30 numerator terms include torque, both rates, angle sines, squared-rate and mixed-rate products with sines, cosine interactions, higher harmonics and extra products. The [ordered dictionary](pend_discover.py) and the first exported law give the exact terms. Each output has its own coefficients. For the denominator allow zero or one active component, with coefficient limited to ±0.85. This guarantees a positive denominator and includes the simulator's normalized inertia determinant. The search vocabulary deliberately includes a representation of the true dynamics.

For each possible denominator feature $h_j$, regress $Y$ and $h_jY$ on the dictionary. Let $R$ and $R_j$ be the residuals. Estimate the common scalar coefficient by minimizing $\|R+c_jR_j\|_F^2$, then clip. Refit on the rescaled targets. The small diagonal regularizer is $10^{-6}$. For each of the four denominator choices, threshold each numerator coefficient times its column RMS at 0, 0.18, 0.35 or 0.65 rad/s², then refit on the retained terms. This adapts [027's selection among polynomial supports](BATCH-MATH.md).

Rank the 16 candidate laws on held-out noisy acceleration errors using squared distances. Clip candidate and observed accelerations to ±900 for ranking, quantize to units of 1/4096 and add two squared acceleration units per retained coefficient in the corresponding integer scale. The first minimal score wins.

| Method | Information or restriction |
|---|---|
| Sparse | Full selection over the 16 proposals |
| Dense | Same denominator search with no threshold or complexity penalty |
| Direct | Same feature dictionary and sparsity selection with denominator fixed at one |
| Cubic | All five linear and 35 cubic monomials in the raw inputs, ridge 0.01. This generic basis respects simultaneous sign reversal. |
| Support | Knows the correct numerator term indices and which denominator coordinate matters. Fits the values from the same observed pairs. |
| Oracle | Exact simulator coefficients in the dictionary, for scoring verification |

Score each law on independent noise-free states and commands. Every reported fraction counts systems, with 128 per block. Each prediction score requires RMS error at most 10% of the true RMS **on each acceleration channel** across 64 samples. All tests use frozen models.

- **Forecast** increases torque magnitude to 3.25–5 N·m with equal probability of either sign, retaining the original state distribution.
- **Folded** also moves elbow magnitude to 2.45–π rad. This test is outside both training ranges.
- **Gravity** uses the folded states at zero rates and zero input.
- **Motor** measures the acceleration change on the same folded state when the applied torque replaces zero torque.
- **Velocity** measures the change between moving and stationary folded states, both at zero torque. This isolates speed-dependent drag and inertial forces.
- **Denominator** requires maximum absolute coefficient error at most 0.05 relative to $(0,-h^2/(AD),0)$.
- **Terms** requires the exact nonzero mask across both numerators. **Recall** requires at least 90% of true nonzero entries. **Decoys** requires no extra terms. These structure scores apply only to the three unprivileged models using the same dictionary.

This is a one-step law test. A good score cannot establish accurate long rollouts, a unique mathematical representation, or independent discovery of basic mechanical principles. The returned law records the numerator term names, two coefficient columns and the three denominator coefficients. True parameters stay outside that export.

## 052 · Can a transition learned without equations stabilize both rods?

On each new pendulum gather 256 independent four-step trajectories. Each begins with $(q,r,v,w)$ drawn uniformly and independently within ±(0.075, 0.075, 0.8, 0.8). Apply independent commands uniform in ±2 N·m each step. The estimator sees five noisy sensor samples and four commands per trajectory. The total simulated motion is 20.48 seconds per system, excluding resets. This differs from 044's single hanging calibration, so comparisons across studies do not measure relative sample efficiency.

Fit a local transition $M=[A\ B]$ of shape 4 × 5. Sum the four observed state-command vectors to form a row $X$ and take the endpoint difference $Y=z_4-z_0$. Stacking the trajectories gives the regression

$$
Y\approx X(M-[I\ 0])^T.
$$

This follows by summing the per-step increments for any linear system. All 20 coefficients are free. Ridge regularization of $10^{-8}$ around $[I\ 0]$ stabilizes the solve. This estimate is approximate under sensor noise and nonlinear motion. A test recovers arbitrary noiseless transition matrices whose first two rows intentionally violate the physical kinematics.

**Learned** uses this fit unchanged. **Kinematic** supplies one extra rule and replaces the angle rows by the current angles plus 0.02 times the predicted rates. **Nominal** receives the analytic Jacobian for the fixed reference payload and drags (0.45, 0.28, 0.10). **Swapped** gets the preceding system's fit with wraparound. **Oracle** receives the actual Jacobian. **Passive** always applies zero torque.

The first export records the transition and ideal linear control gain $K$, giving continuous first action $-Kz$. The actual controller selects discrete actions. The supplemental [gravity test](pend_gravity.py) uses separate observations with varied gravity. Its readouts do not influence the controller.

## 053 · Transfer to genuinely different lengths

First obtain the 256-trajectory source fit as above. Keep each payload and joint drag fixed and change both link lengths. On half the systems increase each length independently by 15–30%. On the other half decrease each independently by 15–30%. Changing both lengths in the same direction simplifies the shift. The estimator never receives their values, change flags or relative scale.

Gather 32 independent four-step trajectories with the new lengths, using the same command and sensor protocol. That is 2.56 seconds of new motion, or one eighth of the source probe count. **Adapted** repeats the increment regression with a diagonal ridge penalty on departures from the source transition. The weights on the two angles, two speeds and motor columns are (0.12, 0.12, 10, 10, 0.03). The assumption that some entries should stay close to the source is supplied.

**Source** reuses its earlier fit directly. **Target** uses just the 32 new trials with 052's weak ridge. **Swapped** uses the preceding system's adapted fit. **Oracle** uses the true new Jacobian. **Passive** applies no torque. A gain over source shows adjustment helped. A gain over target is needed to show value from the earlier fit given the same new observations. The export includes both the source and the adjusted matrix.

## Shared balance test

All active methods use 044's finite-horizon Riccati objective over 120 ticks, the same 41 torques from −5 to 5 N·m, and the same integer ranking. Each tick chooses one action given a fresh noisy measurement. The goal and optimization algorithm are supplied. The fit determines the feedback law. Each method sees the same system, noisy observation offsets, release and disturbance. These tests concern balancing after release near upright. They do not cover swing-up or hardware.

Independently release both absolute angles within ±0.05 rad and both joint rates within ±0.12 rad/s. Half the trials receive independent signed rate impulses with magnitudes 0.20–0.55 rad/s at two seconds. No disturbance flags are supplied. In 053 the kick and geometry groups are balanced jointly. A fallen trial cannot reenter. Its state is held fixed and further applied commands are zero.

| Score | Definition | Systems per block |
|---|---|---:|
| balance | Both absolute angles stay within 0.35 rad through 200 ticks | 128 |
| settle | Balance plus both absolute angles within 0.08 rad at every one of the final 50 samples | 128 |
| clean, recovery | Settle on trials without and with an impulse respectively, including early failures | 64 each |
| longer, shorter | Settle by length shift in 053 | 64 each |
| stable | All eigenvalues of the true local $A-BK$ have magnitude below one | 128 |

Stable is a numerical diagnostic for unconstrained continuous-valued linear feedback on a discrete system. The actual nonlinear plant, noise, torque bound and quantization can produce failures even when that local diagnostic passes.
