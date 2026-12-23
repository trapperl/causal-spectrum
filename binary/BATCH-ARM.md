# Embodiment batch · Predicting and controlling one joint

Can a simulated arm identify a load, reuse a remembered response and decide when a second measurement is worth paying for? These are three independent experiments with separate seeds. The same [arm model](batch_arm.py) also supplies the motion data for 031.

## What counts as evidence

Use one paired difference per block, with 16 independent blocks. A gain above twice its paired standard error supports the claim. A gain below minus two standard errors is adverse. Report other comparisons as inconclusive. Lower is better for **harm**, **extra** and **large_miss**. These exploratory comparisons have no multiplicity correction.

| Study | Main decision fixed before testing | Additional checks |
|---|---|---|
| 028 · Identify the arm | Require higher goal success and forecast accuracy for the fitted arm than both nominal and swapped models. | Compare the full fit with drag removed on goal success. Report the gap to the true-coefficient planner. |
| 032 · Remember or refit | Require better goal success and forecast accuracy on returns than fitting from the brief trial alone. Require fewer harmful choices on changed arms than forced recall. | Report archive use, absolute harm, changes in accuracy versus cold, and the separate return and change scores. |
| 033 · Pay for evidence | Require better goal success and utility than random selection at exactly the same number of extra trials. | Test utility separately against always, never and repeating. Report probe frequency, success, precise stops and large misses. A result against random alone cannot establish the best operating policy. |

For each study, the first named method in the score schema is the reference. Report changes as reference minus comparator. All arms in a group have the same denominator. The 16 forecasts for one arm share a fit, and count as one cluster within a block.

## Physics and sensing

A vertical, uniform rod of length $L=0.5$ m and mass $m=1$ kg carries a point payload $p$ at the tip. The zero angle points down. The hinge has viscous drag $d$ in N·m·s/rad. Command $u$ is torque in N·m. With $g=9.81$ m/s² and $I=(m/3+p)L^2$, the known family of equations is

$$
\ddot q = a u-b\sin q-c\dot q, \qquad
(a,b,c) = \left(1/I,\; gL(m/2+p)/I,\; d/I\right).
$$

The simulator updates velocity first and then angle with a 0.02 s step. Each trial resets to rest at angle zero. Independent Gaussian encoder errors have standard deviations 0.002 rad in angle and 0.04 rad/s in angular velocity. The learner observes only noisy states and commands. It regresses velocity on the time integrals of torque, negative sine of angle, and negative velocity. A ridge penalty centers the coefficients on the 0.65 kg, 0.16 N·m·s/rad nominal arm. Scales are 3, 6 and 1.5. Clip each estimate to [2,12], [16,32] and [0,4] respectively. This regularization is a heuristic because the noisy integrated regressors are correlated.

The full identification trial has 32 time steps. Each of eight successive torques lasts four steps. The values are 3.5, 3.5, 1.75, −3.5, −3.5, 0, 1.75 and −1.75 N·m. The brief trial holds 2.625 N·m for 10 steps.

## Outcomes shared by the three studies

After identification, choose a target with uniform magnitude from 0.12 to 0.45 rad and random sign. As in [024](SCIENTIST.md), search all 625 sequences of four pulses. Here each pulse lasts seven steps and uses one of five torques from −3.5 to 3.5 N·m, spaced 1.75 apart. Rank terminal pairs of angle and 0.1 times velocity by squared distance to the desired angle and zero velocity. Both vectors are quantized to units of 1/4096 by the shared integer scorer. Execute the selected command sequence once in the true simulator. No test errors affect selection.

| Score | Per-world event |
|---|---|
| goal | Final angle error ≤0.04 rad and absolute speed ≤0.35 rad/s |
| precise | Final angle error ≤0.02 rad and absolute speed ≤0.175 rad/s |
| stable | Final absolute speed ≤0.35 rad/s |
| large_miss | Final angle error >0.15 rad or absolute speed >1 rad/s |
| forecast | Final angle within 0.025 rad on 16 separate paths with four continuous torques per path sampled uniformly from [−3.5, 3.5] |

Only the evaluator uses true motion except for the explicitly labeled oracle baseline. The oracle optimizes the same quantized squared-error objective. Another policy can occasionally score a better binary hit rate because the objective and thresholds differ.

## 028 · How much does the individual fit buy?

Each arm independently draws a payload from 0.05 to 1.25 kg and drag from 0.02 to 0.30. Compare the full trial fit with the nominal arm, the same fit with drag set to zero, a fitted model from a different row by cyclic permutation, and an oracle using true coefficients. All use the same target, torque choices and audit paths.

## 032 · Can the learner recognize outdated physics?

Each query gets a private four-entry library fitted from four prior full trials. Payloads are centered at 0.10, 0.38, 0.72 and 1.12 kg with independent uniform offsets of ±0.04 kg. Drag is equally likely to be low (0.025 to 0.07) or high (0.25 to 0.295). Independently pick one prior entry. For exactly half the queries, return that physical regime with fresh sensor noise. For the other half, change the payload by 0.035 to 0.20 kg, increasing it below 0.65 kg and decreasing it above that value. Switch low and high drag by reflecting about 0.16. A change always affects both parameters. Group labels stay hidden.

This adapts [026's signature check](ARCHIVE.md) to a different actuator. The learner simulates the brief trial under each remembered equation. Choose the lowest mean squared residual normalized by the sensor variances, using both channels and the ten post-command readings. Accept when this value is at most 1.60. Otherwise use the cold regularized fit from the brief trial. This is a fixed cutoff, with no claim of probability calibration. The normalized residual itself is the decision variable. No family label, true coefficient, future observation or test outcome enters.

Compare this gate against cold, forced use of the best match, nominal and oracle. **Use** counts choosing a memory. **Harm** counts choosing a memory and missing a goal that cold would reach. Both use all worlds in their group as the denominator. This measures action quality and says nothing about physical safety.

## 033 · What is a second trial worth?

A fresh set of libraries and queries uses the same balanced design as 032. Apply the project's [adaptive evidence idea](NIGHT.md) to continuous motion. Before seeing any second observation, request a full trial exactly when the first signature check declines. On request use the new full fit. Otherwise keep the accepted memory.

Compare requesting the full trial always, never, or on a random permutation of the adaptive request mask. The random policy has the exact same total budget within each block. A repeat control requests on the same rows but repeats the brief trial, averages both noisy measurements and rechecks the library. The evaluator generates paired counterfactual observations, then masks them. Changing any unused second trial cannot affect a policy's initial request or prediction.

Utility awards five points for a successful goal and one point for skipping a second trial, divided by six. This sets the cost of one extra trial at 20% of a successful goal. For a different cost $c$, compare reported goal rate minus $c$ times the extra-trial rate. Repeating is shorter than a full trial. The specified utility charges per request and does not model elapsed time, energy or wear. The cost of building the earlier library is shared across 032 and 033 policies and excluded from the decision charge.

## Interpretation limits

These experiments test motor identification and open-loop action selection in a one-dimensional simulated plant with a known equation family, encoder access and repeatable resets. The controller and plant use the same integration method. Contact, backlash, time delays, mounting changes and measurement bias remain untested. No real hardware or robotics engine is required. A saved example contains evaluator trajectories alongside the fitted parameters. Only the fitted coefficients and, where applicable, the four stored models are for prediction.
