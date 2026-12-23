# 054–058 · Can a learned equation swing a double pendulum?

[Previous results](PEND-RESULTS.md) · [Relations and intervention design](FREE-LAWS.md) · [Equation search](FREE-FIT.md) · [Planner](FREE-PLAN.md) · [Control evaluator](free_control.py) · [Run protocol](../COMPUTE.md)

A single motor at the shoulder drives two rods. The elbow is passive. The challenge is to swing both rods up from rest, catch them and stay upright **without a successful motion to imitate**. In 050 we supplied a demonstration computed from known mechanics. Here the planner gets a fitted acceleration function. It must construct its own trajectory and feedback policy before the first attempt.

## Five questions

| Study | What is learned | What we provide |
|---|---|---|
| 054 | Which coefficients satisfy simple ratios across different fitted equations? | A family of candidate functions from 051, a range of small rational numbers and a ranking rule. The exact evaluator is separate. |
| 055 | Which new measurements reduce uncertainty in velocity effects? | A population of hypotheses, an objective and a menu of possible resets. The learner selects its own probes before seeing the responses. |
| 056 | Which nonlinear acceleration equations predict unseen states? | A broader Fourier and polynomial family, a symmetry assumption and noisy state transitions. |
| 057 | Can those equations drive a swing from hanging to upright? | The observation protocol, actuator, starting state, goal, simulator time convention, trajectory optimizer and feedback algorithm. |
| 058 | What survives an unseen change in rod lengths? | A previously learned equation and, for the adapting methods, a small budget of observations on the new body. |

The jobs use disjoint random streams. In 055 we mine fresh candidate relations with the 054 algorithm and test them on new observations. The design objective targets the velocity contribution. It does not target a particular ratio. In 057 and 058 we fit a new 056 equation for each body. In each control trial the fitted equation used to plan is the learner's own. No prior result files, trained policies or demonstrations enter the experiments. An equation from the first family is not imposed on the broader search.

## Control experiments

The [simulator](pend_discover.py) updates angular rates first and then angles every 20 ms. Angles are the first rod's absolute angle from upright and the elbow's angle relative to the first rod. Each trial starts motionless at $(\pi,0)$. The 0.4 m and 0.3 m rods have masses 1 and 0.65 kg. A fresh body draws its tip load uniformly from 0.05–0.85 kg and joint friction coefficients independently from 0.10–0.46 and 0.04–0.16. The simulator has constant gravitational acceleration of 9.81 m/s².

1. **Collect data.** Draw unordered, independent start states and commands. Each angle is uniform over a full turn, both rates are uniform in ±10 rad/s and torque is uniform in ±5 N·m. Observe the noisy state before and after one step. Each original body supplies 2,048 training observations and 256 selection observations. This is 46.08 seconds of simulated transitions excluding resets. No command sequences are demonstrated.
2. **Fit equations.** Each acceleration estimate is the noisy change in rate divided by the step duration. Identification noise has standard deviations of 0.0001 rad and 0.001 rad/s. Study 057 also fits a model from the same probes at 20 times that noise. State feedback always uses the higher noise of 0.002 rad and 0.02 rad/s. Arbitrary resets and accurate calibration measurements are simulator privileges.
3. **Plan once.** The [optimization code](free_plan.py) receives one callable from the [fitter](free_fit.py), a seed shared across methods and a deadline check. It sees no body labels, true simulator, chosen action sequence or future disturbances. A generic initial guess interpolating between the endpoints is supplied to the optimizer. That guess is not a demonstrated solution. The controller uses a single computed plan for all four trials on a body. Plans failing the numerical feasibility diagnostic are still tested. There is no retry selection on the true system.
4. **Execute.** The motor can use 41 equally spaced torques from −5 to +5 N·m. For 160 ticks (3.2 s) the controller tracks its own path. For 100 more ticks (2 s) it must maintain balance. There is no reset at handoff. Each body has two independent clean trials and two with a shove at 1.6 seconds. Each shove adds a randomly signed velocity increment of magnitude 0.2–0.55 rad/s to each joint. All policies on a trial share the load, measurement noise and disturbance.
5. **Score.** Both absolute rod tilts, wrapped around upright, must be at most 0.35 rad from handoff onward. A speed above 25 rad/s in either measured rate or their sum ends the trial at any time. Failed trials freeze. Settling also requires both tilts at most 0.08 rad throughout the last 50 readings. Every trial counts, including early failures.

### Controls and criteria fixed before the scored runs

- **057.** Require at least 50% of all trials to settle and gains over swapping in another body's learned controller, open-loop launch, removing hold and switching the motor off. Require separate gains over swapped and open-loop on disturbed trials for a recovery claim. Compare the coarse fit and the planner given true accelerations separately. The oracle is a benchmark for this optimizer, not a bound on all controllers.
- **058.** Change each rod length independently by 15–30%, both longer on half the bodies and both shorter on the rest. Retain payload and friction. Each body has its own original fit. Freeze its learned numerator support and denominator frequency, then refit only the numerical coefficients with 160 new transitions (3.2 s excluding resets). Compare with keeping the equation unchanged and completely rediscovering an equation on the new body with 128 training and 32 selection samples. After selecting a structure, both methods re-estimate its coefficients on the same 160 observations. The planner gets no change flag or rod lengths. Require at least 50% settling and gains over frozen, swapped and open-loop to support adapting the structure. A benefit from carrying over the selected terms requires a separate gain over fresh discovery. Report the direction of change, disturbance splits and true-model gap. For zero-shot transfer require frozen settling of at least 50% and a gain over swapped. Compute that last contrast from the paired block counts.
- **Shared controls.** Open-loop launches by rounding the primary plan's torques to the discrete grid, then switches to its learned feedback at handoff. No hold follows the primary controller during launch and then cuts the motor. Swapped uses the next body's entire controller in cyclic order. Passive commands zero throughout. The oracle alone receives exact accelerations for the actual target.
- **Other measurements.** Entry requires reaching handoff within both limits. Capture requires holding for the first 0.4 s. Balance requires a full hold. Clean and hit are settling rates for their respective conditions. Any success and repeatable count bodies with at least one or at least three successful trials out of four. Forecast and fast require at most 10% relative root mean square error on each acceleration over 128 independent noiseless queries per body. Fast uses both rate magnitudes in 10–20 rad/s. The other queries follow the calibration distribution. Feasibility measures consistency of the continuous planned path under its own model.

The simulator evaluates the control models only after all planning. Comparisons with 050 are descriptive. The launch duration, training data, planner and bodies differ. There is no hardware test, vision input, or demonstration of an agent inventing its own mathematical language.

## Cost and light verification

[Suite](free_experiment.py) · [Smoke fixtures](free-results/cpu.json) · [Runner](study_runner.py) · [Review](study_review.py)

- 16 blocks per job. For 054–056 each block has 64 systems per main cohort. For 057–058 each block contains 4 independently fitted bodies with 4 trials per body, giving **64 bodies and 256 trials per job**. Compute paired differences across 16 blocks. A gain greater than two standard errors supports a comparison, a loss of that magnitude is adverse, and the rest are inconclusive. No correction for multiple comparisons. These are exploratory tests.
- Main seed $(50+s)100000$ for study number $s$. Reserve main plus $100j$ for block $j=0,\ldots,15$. Smoke and timing use offsets −200 and −100. The two CPU pilot blocks use −500 and −400, with timing at −600. Development uses separate streams below 10,000,000. No scored seeds are used for tuning.
- NumPy fits the models and solves the trajectory and feedback problems on CPU. CUDA ranks real proposals, probe designs or first motor commands with quantized integer costs. For 057 and 058, equation selection also runs locally on CPU. Inactive rows still participate in the fixed comparison budget, with the action discarded. Wall time includes all control methods and privileged benchmarks. A reported compute time is not the cost of a single fit.
- The host first checks all new tests, then 16 smoke tasks per study with exact CPU and CUDA costs and a separate fixture digest. One GPU job at a time. Each job uses the existing 90-minute cutoff, 25-minute watchdog, 2 GiB CUDA allocator limit, block checkpoints and partial summaries.
- Verify source, smoke, model and summary metadata. Recompute all rates and paired statistics from the counts. Claude replays only block zero, checking the exported example as well. Independent review takes only block $1+((7s)\bmod 15)$ per study. Require exact fixture and discrete export fields. Allow 0.00001 per exported float and at most one percentage point per sampled score. Retain any disagreement. No replay of 003–053.

A fresh CPU pilot can be run at the repository root in the existing environment. Use a new output directory.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s binary -p 'test_free*.py' -v
S=057
OUT=runs/pilot-$S
for stage in smoke full review; do
  python binary/free_experiment.py --profile pilot --study "$S" --stage "$stage" --out "$OUT" || exit 1
done
~~~

For the second review, set CODE to the requested source revision, OUT to the returned study directory, and S to the study number.

~~~sh
python binary/free_experiment.py --profile overnight --study "$S" --stage review --out "$OUT" --commit "$CODE" --peer
~~~
