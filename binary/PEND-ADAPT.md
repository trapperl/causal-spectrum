# 045–047 · A change of load or a passing shove?

[Implementation](pend_adapt.py) · [Checks](test_pend_adapt.py) · [Original balance study](TRIO-BALANCE.md) · [044 outcomes](../results/044-double-pendulum/report.md)

The calibrated controller in 044 suffered when the mass changed before release. Those changes also concentrated payloads around the nominal model. Here the pendulum is already balancing when its payload changes. Swapping masses in pairs preserves the exact payload distribution within every affected subgroup.

## What the system learns

The nonlinear simulator, body geometry, actuator limit, control objective, possible updates and threshold rules are supplied. The original calibration estimates mass and drag from noisy measurements. The robust detector tests new readings against that model and chooses a replacement payload from a grid. The empirical detector independently fits a local transition law from observed states, commands and subsequent readings. It receives no mechanical equations or fitted parameters. In 046 and 047, **both detectors hand off to the same physics-based estimator and controller** after an alarm. The experiment tests whether to update and when. It does not establish that a controller can be learned entirely without mechanics.

## Decisions fixed before the scored runs

Each comparison uses 16 paired block differences. Require an improvement above twice the paired standard error, count a difference below negative two errors as adverse, and call smaller effects inconclusive. Lower is better on false alarms, early warnings and harm. Report individual outcomes without a multiplicity correction. Development bases 6100000–6199999 were reserved for testing. A simple empirical regression using only command amplitude gave frequent false alarms during development. This motivated conditioning on the observed state and discounting extrapolation.

| Experiment | Primary questions | Additional reporting |
|---|---|---|
| 045 · Detect a changed pendulum | Require higher correct decisions for robust than raw, empirical and silent, fewer push_false cases than raw and empirical, detection at least 80% and false alarms at most 5%. | Prompt detection, premature alarms, quiet false alarms and idealized controls. |
| 046 · Adapt while balancing | Require higher changed and overall settle rates for adaptive than stale and fixed. Require harm on at most 2% of all trials. | Compare changed and settle separately against unconditional and empirical updates. Report unchanged performance, rescues and oracle gap. |
| 047 · Transfer the update | Apply the 046 criteria without changing any thresholds. A benefit under simultaneous changes and shoves additionally requires higher changed_push than stale and fixed. | Report each subgroup, false alarms and how often an update loses a previously successful trial. |

## Paired worlds

Reuse [044 physics and calibration](trio_balance.py), with one motor at the shoulder, a passive elbow and 200 ticks of 0.02 s. Shoulder torque has 41 possible values between −5 and 5 N·m. Both absolute angles at release are independently uniform within ±0.05 rad of upright. Initial joint rates are uniform within ±0.12 rad/s. Independent Gaussian noise has standard deviations 0.002 rad and 0.02 rad/s per sensor. All controllers for a given arm share the same initial state, observation noise, parameters, changes and shoves.

The four equally frequent groups cross persistent mass change with a transient shove. Unchanged payloads are uniform from 0.05 to 0.85 kg. Independently draw each shoulder and elbow drag from 0.10–0.46 and 0.04–0.16 N·m·s/rad. Within each changed group, form pairs using a low payload $p$ uniform on 0.05–0.45 kg and a high payload as below. Randomly assign these masses and exchange the members' payloads at their respective event times. Drag stays fixed. All pre-event and post-event payload multisets agree within each subgroup. A swap changes the equations while preserving angular position and velocity, an idealization of an exchange at matched velocity. Pairing occurs inside each block, which is the statistical unit.

| Condition | High payload | Event tick, uniform inclusive | Shove tick if assigned |
|---|---|---|---|
| 045 and 046 | $p+0.40$ kg | 64–80 | 120 |
| 047 | $0.90-p$ kg | 96–112 | Same tick as the event |

The shove adds independent signed changes to both joint velocities with magnitudes uniform on 0.20–0.55 rad/s, before that tick's sensor reading. The new mass first affects the next state. In unchanged trials the event time is used only for pairing and shove scheduling. No event or outcome labels enter the detectors. Only the oracle receives evaluation parameters. Study 047 changes the jump size, event timing and coincidence with the shove together. It cannot attribute a difference between experiments to just one factor.

## 045 · Watch a single stale controller

A 1.6 s hanging calibration estimates the initial parameters. The stale controller freezes them and balances using new sensor readings. All three detectors watch the **same rollout**. Every eight ticks from 56 through 160 inclusive, inspect the most recent 24 transitions. A watcher can raise one alarm while still upright. At tick $j$ it can use readings up to $j$ and torques through $j-1$. It cannot use the command about to be chosen or the resulting state.

- **Robust.** Predict one step from each noisy state and measured command using the original calibrated parameters and each of nine payloads from 0.05 to 0.85 kg in 0.10 kg steps, holding the fitted drags fixed. Divide each velocity residual by 0.03 rad/s and sum the squares of the two normalized errors. Cap each transition's score at 12 before adding across the window. Raise an alarm if the best alternative reduces total cost by more than 14 and differs from the calibration by at least 0.12 kg. One isolated outlier alone cannot supply the required reduction.
- **Raw.** Use the same scores and thresholds without the cap. This tests whether an isolated shove can dominate evidence of persistent change.
- **Empirical.** Regress the two measured velocity increments on the four measured state components and one torque during the first 48 transitions. With design $X$, increments $Y$ and diagonal penalty $\Lambda$ with entries $(0.03/s_i)^2$ for $s=(0.6,0.6,0.2,0.2,0.5)$, set $V=(X^TX+\Lambda)^{-1}$ and $W=VX^TY$. For each later observation row $x$ with measured increment $y$, compute $\|y-xW\|^2/[0.03^2(1+xVx^T)]$. Cap each score at 12 and alarm if the window mean exceeds 3. These are heuristics for scoring residuals and extrapolation.
- **Silent, always and oracle.** Reference decisions of never alarming, alarming at the first scheduled check, and reporting a true change one tick after the event. Always is early on every changed trial by construction. The oracle is an ideal label benchmark.

**Detected** requires a first alarm strictly after the actual mass change. **Prompt** additionally requires that alarm within 24 ticks. **Early** counts alarms at or before the change. All three use every changed case as denominator. **False_alarm** is any alarm on an unchanged trial, with push_false and quiet_false splitting this by shove. **Correct** counts detection on changed trials and silence on unchanged trials, across all arms. A fall ends further measurements, so silence on a failed unchanged trial still counts as no false alarm. Control success is evaluated separately.

## 046 and 047 · Update the controller during balance

Each policy experiences its own resulting trajectory. **Adaptive** accepts one robust alarm, then switches to the best candidate mass using the original fitted drags. **Empirical** follows the same procedure when its independently learned detector fires. Both retain the new estimate afterward. **Always** adopts the best capped-score candidate at every scheduled check while live. It is excluded from detection and accuracy metrics because it never decides whether a change happened. **Stale** freezes the fitted physics. **Fixed** uses the 044 nominal parameters throughout. **Oracle** uses the true parameters from the start and switches immediately when the payload changes. Every policy still observes noisy state.

Reuse the 044 Riccati recursion to obtain the continuous first torque that minimizes the predicted quadratic cost. Completing the square reduces the choice among 41 discrete torques to a nearest-value decision. Clip the target to the torque bounds and use the common quantized integer squared-distance ranker. This quantizes the scalar target after completing the square, so near ties can differ from 044. For fixed accounting, the ranker also scores inactive rows whose torques are discarded. Costs per world excluding the shared fixture are 8,200 in 045 and 49,200 in each of 046 and 047.

| Metric | Meaning and denominator |
|---|---|
| balance, settle | Both absolute angles stay within 0.35 rad for four seconds. Settle also requires both within 0.08 rad on the last 50 samples. Both use all trials. |
| changed, stable | Settle on changed and unchanged trials respectively, each half of the block. |
| changed_push, changed_quiet, same_push, same_quiet | Settle on one quarter of the block. A failure before the event is still a failure. |
| harm, rescue | Of all paired trials, stale succeeded and the method failed, or the reverse. For adaptive and empirical, behavior is identical to stale until an update. |
| detected, early, false_alarm | Same timing rules as 045. Adaptive and empirical updates only. |
| accurate | Detection after the event and a replacement estimate within 0.10 kg of the new value, among **all** changed trials. There is no additional 24-tick deadline for this score. |

No controller is reset after a failure. A single elapsed trajectory supplies all past observations. The tests verify exact mass preservation, label blindness, unchanged decisions before future perturbations, prefix equality with stale before the alarm and the data-only detector running with mechanical prediction disabled.
