# 056 · Can one-step observations reveal a law accurate enough for planning?

[Discovery and evaluator](free_fit.py) · [Development checks](test_free_fit.py) · [Earlier study 051](../results/051-discover-dynamics/report.md)

The learner gets independent reset observations, torque commands and measured changes in velocity. It receives no linked motion sequence, model parameters, arm identity, desired endpoint or trajectory. Each body gets a separate fit. The output is a differentiable acceleration function of two joint angles, two velocities and one applied torque.

## Hypotheses fixed before the scored run

Use 16 paired block differences. An improvement greater than twice the paired standard error supports a comparison. A loss beyond two errors is adverse. Treat other differences as inconclusive. Report the exploratory comparisons separately, without a correction for multiple testing.

- Require higher sparse accuracy than **direct** and **noisy** on each of forecast, velocity and rollout.
- Require at least 90% complete numerator support recovery and at least 95% denominator recovery for sparse.
- Report sparse versus **dense** separately on precise, fast_precise, rollout_precise and support. Development probes at 0.1% relative error gave a ceiling for both fine-sensor models, motivating the additional 0.01% tests.
- Report standard and shifted geometries separately even when every body passes. Development seeds fall within 9100000–9199999.

## Supplied structure

Let $z=(q,r,v,w,u)$ represent shoulder angle, relative elbow angle, their two rates and the shoulder torque. We assume periodic angles, a signed reflection symmetry $a(-z)=-a(z)$, a torque effect linear in the input at fixed state, no products of torque with velocity and at most quadratic dependence on velocities. We search both acceleration components with a common, positive scalar denominator. This is an inductive bias toward a class of mechanical systems.

Generate every distinct integer angular frequency $k=(i,j)$ with $0<|i|+|j|\le3$, keeping just one sign for each pair of opposites. Each of the 12 harmonics contributes seven functions. For $\phi=iq+jr$ these are

$$
\sin(\phi)\,(1,v^2,vw,w^2),\qquad \cos(\phi)\,(v,w,u).
$$

Add the three constant-frequency terms $(v,w,u)$. The resulting 87 columns $X$ replace the smaller vocabulary used in 051. There are 174 possible numerator coefficients for two outputs. The search can choose a constant denominator or any one of the 12 cosines $h=\cos(\phi)$. No particular angle or set of numerator terms gets priority. The family is

$$
\widehat a(z)=\frac{X(z)W}{1+c\,h(z)},\qquad -0.95\le c\le0.95.
$$

This bound keeps the denominator at least 0.05 for real angles. The learner chooses the frequency, the scalar $c$, the numerator support in each output and the coefficients. It cannot infer that this entire physical family is necessary or unique.

## Observation protocol

Payload is uniform in 0.05–0.85 kg, shoulder drag in 0.10–0.46 and elbow drag in 0.04–0.16. Half the bodies have standard 0.4 m and 0.3 m rods. One quarter has both lengths shortened and one quarter has both lengthened. Each length changes independently by 15–30% in the assigned direction. All three groups are calibrated on their own bodies. This tests a common discovery procedure across geometries. Reusing one body's fitted equation on another body is a separate transfer test.

For each body, draw 2,048 training and 256 validation resets independently. Both joint coordinates are uniform on $[-\pi,\pi]$, both speeds on $[-10,10]$ rad/s and torque on $[-5,5]$ N·m. Each reset provides one 0.02 s step. Perturb the initial and final sensor readings independently, keeping torque exact. The training target is measured velocity change divided by elapsed time. The fine identification bench uses Gaussian standard deviations of 0.0001 rad and 0.001 rad/s. A matched control multiplies the same noise samples by 20, reaching the sensor scales used for live balance. Reset coverage and calibration precision are substantial advantages.

## Discovery and comparison

For each candidate denominator, solve the linear least-squares problems for $Y$ and $hY$ separately against the basis. Write their residuals as $A$ and $B$. The best scalar for the cross-multiplied equation minimizes $\|A+cB\|_F^2$, so it is the clipped value of $-\langle A,B\rangle/\|B\|_F^2$. A small ridge of $10^{-9}$ stabilizes the normal equations. The unit denominator fixes $c=0$.

Rank all 13 resulting dense laws on validation acceleration error. Hold the chosen harmonic fixed. For each output, form masks retaining coefficients above 0, 2, 4, 7 and 12 estimated standard errors in magnitude. These scales use the residual variance and diagonal of the inverse regularized Gram matrix. Measurement errors enter both sides, so the scales are selection heuristics. Refit coefficients and the common scalar separately for each candidate support. Rank the five options on validation error plus twice the mean training residual variance per retained coefficient. Validation data serve both selection stages. Test data never feed either stage.

The shared ranker divides accelerations by four, clips the scaled values to ±900, then quantizes in units of 1/4096 before integer squared errors. It charges 13 + 5 costs for each of two sensor levels, or 36 per body plus the common fixture. The validation penalty uses the same squared-error units. Ranking and fitting are separate operations.

| Method | Model |
|---|---|
| sparse | Selected harmonic, selected support, fine bench |
| dense | Same harmonic after the first selection stage, every numerator column retained |
| direct | Dense Fourier model with a constant denominator, fine bench |
| noisy | Complete two-stage search with 20 times the sensor noise |

The direct comparison measures the combined effect of permitting a denominator and selecting a sparse form. The dense control isolates the support selection stage.

## Evaluation

Use 96 unseen states per body with independent angles in the training range and both speed magnitudes uniform between 10 and 15 rad/s, with random signs. These speeds are outside the calibration range. Evaluate both the learned and simulated laws at the same points. The relative root mean squared error must meet the threshold independently on **each** acceleration channel.

| Measure | Criterion |
|---|---|
| forecast | Full acceleration at most 0.1% relative error. Standard and shifted report the two length groups separately. |
| gravity | Same test after zeroing both rates and the torque. |
| velocity | Same test on the difference between free motion at high speeds and zero-speed, zero-torque motion. |
| motor | Same test on the difference with and without torque. |
| precise, fast_precise | Forecast and velocity tests respectively at 0.01%. |
| rollout, rollout_precise | At 12 steps, both terminal joint coordinates within 0.002 or 0.0002 rad respectively. |
| support | Both sets of nonzero numerator terms agree with an independent numerical reconstruction. |
| denominator | Matching frequency with absolute scalar error at most 0.001. |

The rollout uses 12 fresh sequences per body, arbitrary initial angles, rates within ±3 rad/s and independent torques within ±5 N·m at each step. Integrate velocity before position, without measurement correction. Compare unwrapped joint coordinates directly. Mark a predicted rollout as failed if a state magnitude reaches 1,000. The denominator for each rollout rate is 12 times the body count. All sequences for a body remain inside the same block.

**Independent numerical reference.** After fitting, the evaluator alone probes the simulator without noise at a 16 × 16 grid of angle pairs. Seven velocity and torque settings per node separate the polynomial coefficients by interpolation. A discrete Fourier projection finds the cosine multiplier that eliminates energy outside the allowed harmonic span. The evaluator requires a unique such frequency to numerical tolerance, sets coefficient magnitudes below $10^{-8}$ to zero and checks the resulting equation against independent off-grid simulator accelerations. This is a numerical check of support in the chosen basis. No exact symbolic identity or historical novelty claim follows.

## Reuse

The callable returned by `fit(train, valid)[i]` accepts a single state and command or an array of shape `(..., 5)`. Its output has shape `(..., 2)`. Complex inputs permit differentiation by complex step. The export contains the weights, frequency index and scalar. A caller can reconstruct it using `Law(**payload)`. To test transfer, `refit(source, train)` keeps the source's frequency and numerator support while fitting new coefficients and a new scalar on the target body's training pairs only.
