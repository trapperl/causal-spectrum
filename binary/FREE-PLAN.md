# Planning from an acceleration model in 057 and 058

Can a model fitted to independent transitions support a whole swing from hanging,
a catch, and a two-second hold? Each planner receives one acceleration callable
and an initialization seed. It gets no trajectories, successful actions, physical
parameters, or rollout scores. Even the privileged comparator runs the same
optimizer, substituting an exact acceleration callable. Only the evaluator and
the test fixture have access to the simulator.

## What the experiment supplies

The state contains two angles and their rates. The second angle is relative.
The experiment specifies the hanging and upright endpoints, a 20 ms clock,
velocity-first integration, one motor, the torque limits, and noisy state feedback.
The planner assumes differentiability and an affine dependence on motor torque.
It also supplies an optimizer, costs, an initialization family, and a feedback
algorithm. Discovering an acceleration function is a narrower claim than
discovering those assumptions or learning control from raw sensor images.

## Finding a launch

1. Optimize a sequence of angle pairs over 160 ticks. Duplicated endpoint
   positions impose zero initial and final rate. Start with a single sine wave
   around the hanging angle with amplitude sampled uniformly from 0.9 to 1.1
   radians. Ramp in the wave over the first third and interpolate smoothly to
   upright over the final quarter. The other angle starts at zero throughout.
   This guess has no assigned torques and can violate the learned dynamics.
2. Finite differences of three consecutive angle pairs give the current rate
   and required acceleration. Query the model at torques −3 and +3. Project
   the required acceleration onto that line to recover a continuous torque
   and the perpendicular acceleration error.
3. Minimize squared residuals for torque (weight 0.025), each absolute link
   speed (0.01), perpendicular error (0.32), and smooth excess over torque
   magnitude 4.6 (softplus sharpness 18). These weights multiply residuals
   before squaring. Divide the torque and speed weights by 1, 6, 100, and
   1000 in successive stages capped at 65, 34, 20, and 8 damped Gauss–Newton
   iterations. Use complex-step derivatives, group adjacent transitions in
   pairs, and solve the block tridiagonal normal equations by cyclic reduction.
   A guard runs at least once every ten iterations.
4. Clip continuous reference torque to ±5. Report the largest absolute
   component of one-step state mismatch against the reference. A value below
   0.005 counts as feasible under that model. This check precedes command
   quantization. All attempts proceed to execution, including infeasible plans.

## Closing the loop

Linearize the same callable along the candidate and at the upright target.
A backward Riccati recursion accounts for the predicted drift at each tick.
It includes 141 terminal updates to approximate stationary hold gains. During
execution, wrap measured angle deviations, apply the affine feedback law,
and rank 41 commands in steps of 0.25 by proximity to the clipped request.
The last gain is reused for all 100 hold ticks. Reaching the nominal final
reference never moves the actual state. A successful launch requires the
simulator to get there by applying the chosen actions.

The optimizer is local. Large changes in the body, model error at high rates,
quantization, and saturation can each spoil a plan. Compare feasibility with
actual settlement and with the matched oracle. A failed oracle highlights
a limitation of the planning or execution setup and says little about the
quality of the fitted equation on its own.

Run the focused checks from `binary/` with `python -m unittest test_free_plan`.
