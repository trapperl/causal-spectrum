# 048–050 · Swing up, capture and hold

[Simulator and experiments](pend_swing.py) · [Nominal demonstration](pend_paths.json) · [Tests](test_pend_swing.py) · [044 mechanics](TRIO-BALANCE.md)

Each scored trial starts at rest hanging straight down. A shoulder motor must bring both links up in 2.8 seconds and keep them upright for another 2 seconds. The elbow has no motor. Neither link is reset during a scored trial. The controller has one attempt.

## What is learned

The **library** learner gets one demonstration from a supplied nominal model, unlabeled local transition observations on 16 other training pendulums, and sensor histories. It estimates how a small change in each state coordinate or motor command will affect the next state at each point of the demonstration. It selects a local model for an unfamiliar pendulum from one short, noisy calibration. Its estimation and retrieval algorithms receive no masses, drag coefficients, gravity equations, simulator derivatives or future states of the test trial.

We supply **substantial structure**. The learner knows which channels are angles, speeds and torque, how to compare angles modulo one turn, and which path to track. It receives clean, paired training resets even at states that are difficult to reach physically. We choose a locally affine approximation, time horizon, costs, torque grid and feedback algorithm. The nominal demonstration itself uses known mechanics. This experiment measures discovery of local motion and its reuse in control. It cannot establish autonomous discovery of the global equations or of a swing-up strategy from scratch.

## Decisions fixed before the scored runs

| Study | Primary question | Additional controls |
|---|---|---|
| 048 · Launch | Does feedback around one reference improve entry over open-loop playback, shuffled commands and applying the upright controller throughout? Require all three gains. | Compare with no torque. Report transient reaches separately so flying past the target cannot count as a successful landing. |
| 049 · Capture | Does selecting a dynamics model from a sensor library improve capture over the nominal and swapped choices? Require both gains. | Compare separately to fitting the supplied equations and to knowing the test parameters. |
| 050 · Hold after a disturbance | Does the library improve overall settling over nominal feedback, open-loop launch and removing feedback after handoff? Require all three gains. | Score clean and perturbed trials separately. Require a separate improvement over nominal on perturbed trials to claim a benefit under disturbance. Compare with the equation fit and true parameters. |

A favorable mean difference must exceed twice the standard error of the 16 independent paired block differences. Less than negative two errors is adverse. Otherwise the comparison is inconclusive. No adjustment for multiple comparisons. Overspeed is an adverse event. Report it even when a method scores well elsewhere. Pilot bases 6200000–6299999 are separate from scored runs.

## Simulator and observations

Use 044's nonlinear, velocity-first simulator and 0.02 second ticks. Draw independent test payload and shoulder and elbow drag uniformly from 0.05–0.85 kg, 0.10–0.46 and 0.04–0.16 N·m·s/rad. The initial shoulder angle is π, the relative elbow angle is zero and both rates are zero. True tilt is the larger absolute deviation of the two **absolute** link angles from straight up, measured modulo one turn. Feedback at each tick sees both joint angles and rates with independent Gaussian noise, standard deviations 0.002 rad and 0.02 rad/s. All alternatives on each arm share the initial state, observation noise and any impulse. Every executed torque is between −5 and +5 N·m in increments of 0.25 N·m.

In 049 and 050 there is one separate hanging calibration before the scored launch. Use the same 80-tick torque sequence and noise as 044. After that trial, release at rest hanging down. The 048 controller uses no test calibration.

### One fixed demonstration

The stored path has 141 states and 140 torques. The 044 nominal payload is 0.45 kg and the two drags are 0.28 and 0.10. Offline, optimize intermediate joint angles for a path from the hanging state to upright. Constrain both endpoint velocities to zero. Recover velocity by first differences, then acceleration by second differences. Inverse dynamics supplies both required torques. Damped Gauss–Newton penalizes shoulder effort, absolute link speeds, shoulder torque beyond 4.7 N·m and any required elbow torque. As the penalties rise the last two terms dominate. Four minimum-norm corrections enforce zero elbow torque. In development, initial swing amplitude, frequency, duration and effort limit were varied to find a feasible nominal path. The complete selected construction is in the offline function `prepare()`. The study reads its pinned demonstration across machines. The tests check every discrete transition independently to 0.00000000002 absolute error with shoulder torque alone.

The demonstration contains continuous-valued shoulder torques. Both playback and feedback must use the quantized actuator on scored trials.

### Identifying local dynamics

Generate a fresh library per block with 16 training pendulums drawn independently from the same distribution. Store a noiseless hanging calibration on each one. Rank the 16 traces by squared distance to the noisy test calibration over 80 states, weighting angular errors ten times as much as rate errors before squaring. This uses the sensor noise ratio. Reuse the closest model. The procedure does not require matching the test arm to a known training identity.

At each of 141 reference states, including upright with zero input, measure one clean transition at the reference command. Then independently measure two opposite perturbations of each of the four state coordinates and the command. Use 0.003 rad for angles, 0.015 rad/s for speeds and 0.06 N·m for torque. Each pendulum supplies 1,551 one-step training observations plus a calibration. These training resets are a simulator privilege. They do not modify the test trial.

If the commands and states in the demonstration are $u_j,z_j$, estimate

$$
e_{j+1} \approx A_j e_j + B_j (u-u_j) + c_j.
$$

Here $e_j$ is state error relative to the demonstration. The five columns of $[A_j,B_j]$ are differences of observed transitions divided by twice the corresponding perturbation size. The offset $c_j$ is the observed next reference-state transition minus $z_{j+1}$. Compute all local laws from the observation arrays.

### Feedback and comparisons

Use 044's 120-step quadratic planning objective on the estimated upright dynamics for terminal value and post-launch feedback. During launch, penalize tracking errors with diagonal weights 8, 8, 0.2, 0.2 and squared deviation from the reference command with weight 0.035. Backward recursion includes the predicted displacement $c_j$. The optimal continuous command is affine in measured tracking error. Each step ranks the 41 feasible torques by squared distance to that command after clipping. This is a local approximation with a discrete current decision. The future inputs in the quadratic value recursion are unconstrained. During hold, rank by 044's state value plus effort. Use the shared integer ranker and choose the first minimum in ties. The number of decisions per study is fixed. Computed choices after failure are masked.

- **048** uses nominal feedback around the demonstration, open-loop playback, a random permutation of playback torques per arm, direct use of the upright stabilizer from the hanging position, and passive motion. All except passive use the same nominal stabilizer after launch.
- **049** compares library retrieval to nominal feedback, the previous row's selected library model with wraparound, fitting the physical parameters using 044's equations, and the true parameters. For the last two controls, generate the local transition probes in the supplied simulator using the fitted or true parameters. All five share the same objective and demonstration. Even the true-parameter controller uses this fixed reference.
- **050** uses library retrieval, nominal feedback, playback with the selected library's terminal controller, library feedback with no torque after launch, the equation fit, and true parameters. Half the trials receive a surprise signed velocity increment on each joint at 1.4 seconds, before the feedback measurement. Each magnitude is uniform from 0.20 to 0.55 rad/s. The controller receives no perturbation label.

## Outcomes

Scoring uses true states. Stop a trial and freeze its display if either joint rate or the absolute distal angular rate exceeds 25 rad/s. This guard limits extreme trajectories of the discrete integrator. It does not eliminate time discretization error. Beginning at the 2.8 second handoff, the first tilt beyond 0.35 rad also ends a trial. No command can undo a failure. Previous milestone scores are retained.

| Score | Event |
|---|---|
| Reach | Both links entered the 0.35 rad band at least once during launch, including handoff, before any speed stop. |
| Entry | Both links were in that band at handoff without a prior speed stop. |
| Capture | Entry and no exit or speed stop for the next 20 ticks (0.4 s). |
| Balance | Entry and no exit or speed stop for all 100 hold ticks. |
| Settle | Balance plus tilt at most 0.08 rad during the final 50 readings. |
| Overspeed | The speed guard terminated the trial. |
| Clean, kicked, entry_kicked | Settling in each subgroup of 050 and entry after a shove. Each denominator is half the block. |

All other scores use the full block denominator. Settling imposes no separate final-speed threshold. These are controlled simulator results with one fixed path and sensor setup. They do not establish hardware performance.
