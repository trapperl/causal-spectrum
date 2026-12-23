# 038–040 · Can the controller use coupling, recover from a push and choose a test?

[Simulator and policies](trio_arm.py) · [Tests](test_trio_arm.py) · [Earlier single-joint design](BATCH-ARM.md) · [Earlier probe comparison](BATCHES.md)

These experiments isolate three uses of a world model in simulation. The controller knows the geometry, actuator interface, family of equations and starting pose. It estimates physical parameters from noisy sensors. All task-specific arm fits start from scratch.

## Decisions fixed before the scored runs

Use the 16 paired block differences as independent observations. Report each difference separately. Require an improvement above two standard errors to support a claim. A loss beyond two errors counts against it. Smaller differences are inconclusive. For large misses, lower is better. These exploratory comparisons have no adjustment for multiple testing.

| Study | Required comparisons | Additional checks |
|---|---|---|
| 038 · Two-joint identification | Fitted dynamics must improve goal success and forecast accuracy over nominal, diagonal and swapped models. | Report the true-parameter plan, precision and large misses. |
| 039 · Midcourse recovery | On disturbed trials require more successful stops than open, stale, nominal and diagonal, and fewer large misses than open. | Report undisturbed performance separately. A reliable loss on clean trials limits any claim of general benefit. |
| 040 · Competing probes | Require better overall identification than the trace, motion, uniform and blind controls. Test forecast improvement over the midpoint separately. | Report shoulder, elbow, bent and right-angle scores and the frequency of reversals. |

Development bases 5200000–5299999 are reserved for testing. A development check at lower sensor noise and higher torque bounds gave ceiling performance in 038. We increased the noise and limited the motors in 038 and 039. The original right-angle pose gave similar probe choices in 040, motivating a balanced test that also includes a bent pose. The pose comparison is exploratory.

## World and observations

A horizontal robot arm has two uniform rods of lengths 0.4 and 0.3 m and masses 1 and 0.65 kg. The state consists of the shoulder angle $q$, relative elbow angle $r$, and their angular velocities $v,w$. Angles are in radians. A point mass $p$ attaches to the tip. Viscous hinge drags $f,g$ are in N·m·s/rad. The model excludes contacts, joint stops, motor lag, sensor latency and out-of-plane forces.

Define $h=0.12(0.325+p)$ and $d=0.09(0.65/3+p)$. For shoulder and elbow torques $u_1,u_2$ the dynamics are

$$
\begin{bmatrix}
0.16(1/3+0.65+p)+d+2h\cos r & d+h\cos r\\
d+h\cos r & d
\end{bmatrix}
\begin{bmatrix}\dot v\\\dot w\end{bmatrix}
+
\begin{bmatrix}
fv-hw(2v+w)\sin r\\
gw+hv^2\sin r
\end{bmatrix}
=
\begin{bmatrix}u_1\\u_2\end{bmatrix}.
$$

Evaluate accelerations at the current state and update velocity before position with a 0.02 s step. A reset starts at rest at $q=0,r=\pi/2$ unless another pose is specified. Independent Gaussian noise corrupts the two angles and both speeds, with standard deviations 0.006 rad and 0.072 rad/s in 038 and 039. The eight fixed calibration torque pairs in the source last six ticks each. The exact initial state is known.

Extending the integrated fit from 028, solve inverse dynamics on the measured trajectory. After subtracting the torque at zero payload and drag, the equation is linear in $p,f,g$. Evaluate the three unit coefficient directions, accumulate their impulses from reset through each tick, and regress against cumulative applied impulse minus the known contribution. Scale the two rows by dividing by 0.006 and 0.002. The ridge penalty on deviation from $(0.45,0.28,0.10)$ uses diagonal weights $(16,64,400)$. Clip the three estimates to $[0.01,1]$, $[0.01,0.60]$, $[0.01,0.25]$. The weights are fixed regularizers. The integrated measurement errors are correlated.

## 038 · Two-joint identification

Draw $p,f,g$ independently and uniformly over $[0.05,0.85]$, $[0.10,0.46]$, $[0.04,0.16]$. Both joints must move independently signed distances of 0.16 to 0.52 rad from reset and stop in 32 ticks. A goal requires both absolute angle errors at most 0.04 rad and both speeds at most 0.35 rad/s. Precision halves both thresholds. A large miss has any error above 0.15 rad or speed above 1 rad/s.

Each model generates nine plans. For each joint choose an acceleration switch at 3/8, 4/8 or 5/8 of the horizon. Solve for the two accelerations that satisfy the discrete position and terminal rest constraints. Convert that trajectory to torques by inverse dynamics. Average every four ticks and clip the shoulder and elbow to ±1.8 and ±0.55 N·m. Roll out these held commands, then minimize quantized squared terminal error with speeds weighted by 0.12 before squaring. Plans use the same nine templates, so the issued torques can differ by model.

Compare fitted parameters with nominal values, another row's fit by cyclic permutation, true parameters, and the same fit with off-diagonal inertia and both velocity coupling forces zeroed during planning. Evaluate every command in the full simulator. The true-parameter plan can miss goals because of torque limits, the discrete menu and the scoring objective. For the separate forecast check, reset and predict eight unseen paths per arm. Each path has four independent six-tick torque pairs drawn uniformly within ±1.5 and ±0.4 N·m. Both final angles must be within 0.025 rad. All eight share the same fit and contribute to one block mean.

## 039 · Midcourse recovery

Use fresh arms and the same targets and calibration distribution. Start every controller on the same fitted plan. At tick 16 randomly assign half the arms a sudden velocity change on both axes, each independently signed with magnitude 0.35 to 0.75 rad/s. This models an external impulse without changing the payload. The controller receives no group label.

Open continues the original plan. Replan uses one noisy post-impulse state to generate and score nine new 16-tick plans. Nominal and diagonal replan from the same reading with the respective model from 038. Stale uses one state immediately before the possible impulse, with identical measurement noise. With no disturbance, stale and replan must agree. Each method has the same remaining time and actuator limits. This tests one feedback update. A hit suffix indicates an imposed disturbance, including a disturbance that the controller failed to correct.

## 040 · Competing probes

Study 034 found little gain over maximizing aggregate sensitivity. Here shoulder and elbow friction can favor different actions. Draw a center uniformly in $[0.1,0.8]\times[0.21,0.35]\times[0.075,0.125]$. One candidate pair varies only shoulder drag by ±0.05 to ±0.10 around that center. The other varies only elbow drag by ±0.012 to ±0.030. Calibrate each candidate separately with higher-quality sensors, standard deviations 0.001 rad and 0.012 rad/s. The policy knows which pair matters. The hidden member is an independent fair draw.

Balance the two joint choices and two poses within every block. Start either at the standard right angle or bent with $r=2.3$ rad. A probe has 18 ticks, with torque norm 0.5 N·m at every tick. Choose among 16 evenly spaced directions and four possible sign patterns for the last two of three equal intervals. Equal squared torque and duration do not imply equal mechanical work.

Following the project’s R185 comparison of quadratic forms, predict the four terminal states and whiten by the single-readout noise scales of 0.009 rad and 0.06 rad/s. Put the two within-pair difference vectors into the columns of $D$. Direction maximizes the relevant diagonal entry of $D^T D$. Trace maximizes their sum. Motion maximizes the squared whitened displacement of the mean prediction. Uniform samples one of the same 64 probes. A reversal requires each direction's preferred probe to beat the other's by more than $10^{-8}$ on its own diagonal.

Each policy receives only one noisy terminal measurement, paired across methods. Choose the nearer of the two relevant predictions by quantized squared error. Blind always picks the first member. Report identification and forecast accuracy on eight new torque paths from the **standard reset** as in 038. Midpoint predicts the average of the two candidate forecasts. The experiment tests selection among calibrated alternatives under known geometry. Independent identification of arbitrary arms is a different task.
