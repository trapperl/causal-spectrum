# 059 · Identifying a nonlinear law from a continuous trajectory

[Estimator](living_fit.py) · [Tests](test_living_fit.py) · [Continuous protocol](living_control.py) · [Acceleration model from 056](FREE-FIT.md)

Can a simulated pendulum learn a usable equation from its own motion without resetting the mechanism to chosen coordinates? The inputs to each fit are an ordered sequence of noisy observations and the actual motor commands. There is no plant call, geometry label, previous fitted law or successful swing demonstration in the estimator.

## What the learner receives

The state channels are shoulder angle $q$, relative elbow angle $r$ and their angular rates $v,w$. A single shoulder motor receives a signed torque in N·m. The learner knows the channel meanings and the 0.02 s sample period. The identification bench supplies Gaussian measurement noise of standard deviation 0.0001 rad and 0.001 rad/s. These sensors are more precise than live swing feedback. Noiseless states stay with the evaluator.

The estimator needs one more state than commands. For each transition it forms

$$
z_t=(q_t,r_t,v_t,w_t,u_t),\qquad y_t=(v_{t+1}-v_t,w_{t+1}-w_t)/0.02.
$$

A sensor reading can belong to two adjacent transitions. Observations are temporally correlated. An entire trajectory on one mechanism contributes one fitted law. Thousands of observations on it cannot substitute for thousands of independent mechanisms.

## Acquiring evidence

Start the experiment hanging. Draw prompts uniformly from −5, −3, 3 and 5 N·m. Hold each prompt for a random duration uniformly selected from 3 through 13 ticks. Truncate the last hold to end on budget. Independent prompts can repeat. During exploration blend each prompt with a rate-dependent braking command. Define

$$
\lambda=\operatorname{clip}_{[0,1]}\max\left(
\frac{|v|-4}{3},\frac{\max(|w|,|v+w|)-8}{5}\right).
$$

Apply the nearest legal torque to $(1-\lambda)u_{\rm prompt}-\lambda\operatorname{clip}_{[-5,5]}(2v-w)$. Legal torques run from −5 to 5 in increments of 0.25 with ties rounded to even. This feedback uses current measured rates alone. It reduces excessive speeds without guaranteeing a hard limit. Record the applied commands because they can differ substantially from the random prompts.

The [continuous protocol](living_control.py) connects every phase by simulated motion. In particular, [braking](living_brake.py) after a swing dissipates energy before further exploration. Development tests of immediate exploration near upright exposed occasional excessive speeds. The additional braking phases were chosen in response to that observation. The experiment scores actual speeds independently.

| Fit | Data available at estimation time | Transitions |
|---|---|---:|
| Early | First exploratory window | 512 |
| Revised | Entire history through the next exploratory window, including both braking intervals around the first swing and that live attempt whatever its outcome | 3,572 |
| Recent | Last 1,600-step exploratory window on the current mechanism | 1,600 |

The recent fit can start at any measured state. It assumes its window has stable dynamics. The experiment schedules the new window for all bodies. A separate detector decides whether to use the resulting policy. The estimator does not identify a change point or decide when to run. A window of 1,600 transitions spans 32 simulated seconds and includes 1,601 observed states.

## Supplied structure and learned terms

Reuse 056's 87-column real Fourier dictionary. Angles are periodic. The two acceleration responses are odd under simultaneous sign reversal, affine in torque and at most quadratic in the rates. They share a denominator that is either one or $1+c\cos(iq+jr)$ for a distinct frequency with $0<|i|+|j|\le 3$ and $|c|\le 0.95$. No harmonic gets special priority. The model vocabulary and choice of coordinates are significant prior information.

1. Fit dense candidates for the constant denominator and all 12 harmonic denominators using the [056 regression](free_fit.py). Choose the candidate with the smallest observed acceleration error, summed over both channels and all steps.
2. Multiply each acceleration target by the estimated denominator. For each output fit its own numerator with design matrix $X$ and inverse regularized Gram matrix $V=(X^T X+10^{-9}I)^{-1}$. From the full fit estimate the residual variance $s^2$ as squared residual norm divided by the number of observations minus 87.
3. Remove the retained term with the smallest $w_j^2/V_{jj}$ whenever the value is below $16s^2$. Recompute the reduced regression by a rank-one update of both the inverse and coefficient vector. Keep the original variance estimate throughout. This backward elimination lets correlated Fourier terms compete as each decision changes the remaining fit.
4. Refit both sparse numerators and the scalar denominator factor together on the chosen supports. Return a differentiable [Law](free_fit.py) for the swing planner. No torque trajectory or feedback gains are part of this fit.

The four-standard-error scale is a pruning heuristic. Differencing noisy velocities induces dependence and the regressors contain measurement error. No significance level is attached to the threshold. Selection and refitting use the same stream. The diagnostic function reports in-sample errors by channel, number of terms and selected harmonic index. A low training error alone does not establish accuracy outside the region the pendulum visited.

## Evaluation and limitations

The [evaluator](living_control.py) keeps independent forecast queries out of all fitting and planning. It also compares actual swing outcomes at common physical states. Compare the revised and early forecasts separately from the control outcomes, and the recent and stale forecasts on changed mechanisms. The recent fit discards older data. Results can therefore depend on both observation count and movement coverage.

[Development tests](test_living_fit.py) check timing alignment, command quantization, the reduced least-squares updates against direct solves, generalization from a continuous series to unseen states, and compatibility with the planner's complex derivatives. They include nonzero initial angles and rates, and mechanisms with both links shortened or lengthened independently by 15–30% in the same direction. Development seeds are in 12000000–12099999. The controls, estimator and error limits concern this simulator and do not establish hardware safety.
