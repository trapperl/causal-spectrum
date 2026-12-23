# 060 · Can a learned scaling rule drive the very first swing?

[059 results](LIVING-RESULTS.md) · [Data](scaling_data.py) · [Scaling model](SCALING-FIT.md) · [First swings](scaling_control.py) · [Runner](scaling_experiment.py) · [Audit](scaling_audit.py)

In 059 we saw a shoulder torque coefficient change almost exactly as inverse upper length squared in two examples. We made that comparison ourselves after the experiment. Here the learner estimates how each term varies across many bodies. We test its fitted exponents, its physical predictions and the swing it plans before moving a new pendulum.

## What the learner gets

Each of 16 independent families has a different hidden tip mass and two friction coefficients, drawn as in 059. These stay fixed across that family's 17 training bodies and eight new bodies. Only the two rod lengths vary. The learner sees both lengths exactly, including on a new body. It has no mass or friction readings. Each family learns from scratch.

- **Sources.** The reference lengths are 0.400 and 0.300 m. Include this reference and 16 pairs of lengths between 80% and 120% of reference. Vary each length independently across strata. Select the best separated of 32 candidate designs using lengths alone. Each training pendulum starts at rest hanging down. Excite its motor for 2,400 consecutive steps, or 48 simulated seconds. Fit its acceleration equation from noisy angle and rate measurements and applied torques. No demonstrations or resets within a history.
- **Scaling.** The fitter sees those 17 equations and length pairs. It estimates real exponents for all eligible coefficients by the same procedure, with a two-term alternative for mixed effects. We supply periodic basis functions, shared denominator structure, and the power-law family. The learner chooses which terms to keep and estimates their signs, amplitudes and exponents. The hypothesized exponent values occur only in the scoring test. [Method and limitations](SCALING-FIT.md).
- **First try.** Predict each new equation from the two lengths, plan a swing and fix the feedback gains before trying any of the eight targets. No calibration moves, target fitting, retries, selection among starts or motion traces from other targets. Live sensor feedback is available throughout the swing. The optimizer, the goal, the safety damping rule and the four state channels are supplied.

| New bodies per family | Lengths relative to reference | Purpose |
|---|---|---|
| 2 inside | Both 90–110% | Interpolation, at least 0.02 normalized distance from every source |
| 2 longer | Both 123–135% | Extrapolation |
| 2 shorter | Both 65–77% | Extrapolation |
| 2 mixed | One 123–135%, the other 65–77%, once each way | Can it distinguish the effects of the two rods? |

There are 128 new bodies including 96 outside the training range. They are paired across policies. The independent unit is the family, so there are 16 independent blocks. Source measurements use 0.0001 rad angle noise and 0.001 rad/s rate noise. Live feedback has 20 times those standard deviations.

## What counts as success

The following decision rules are fixed before the scored run. For a paired comparison, use the mean of the 16 within-family rate differences and the sample standard deviation of those differences divided by four. A gain above two such standard errors supports a comparison. A loss beyond two is adverse. Otherwise report the comparison as inconclusive. No adjustment for multiple testing.

1. **Discover the rule.** For the direct motor torque coefficient in the shoulder acceleration numerator, require both exponents within 0.10 of the hypothesized pair $(-2,0)$ in at least 13 of 16 families, with a supported gain over shuffled geometry labels. Missing terms and sums of powers count as misses. Report every estimate. In addition, require the full shoulder response to torque within 2% on at least 90% of new bodies. Evaluate the change in acceleration between torques of −1 and +1 N·m at 33 elbow angles from 0 to π, requiring every angle to pass. This catches errors elsewhere in the equation.
2. **Use it on the first try.** Require at least 70% settled overall and 60% among extrapolations. On extrapolations require supported gains over the nearest training equation, the affine model and shuffled labels. Report all four subgroups. A body starts hanging still, has 3.2 s to swing up and 2 s to hold. Both absolute tilts from vertical must stay within 0.35 rad from handoff and within 0.08 rad over the final 50 readings. Exceeding 25 rad/s in either joint rate or their sum disqualifies that attempt. Infeasible plans, overspeeds and falls stay in the denominator.
3. **Does this specific term matter?** Require a supported gain on extrapolations over the same predicted equation with only the direct shoulder torque coefficient held at its predicted reference value. Replan with identical optimizer initialization. This tests the consequence of changing one coefficient. It cannot establish that this equation is the only way to solve the task.

## Matched controls and diagnostics

Every branch gets the same initial state, sensor noise, controller budget and [planner](FREE-PLAN.md). Each has a single shoulder motor with 41 commands from −5 through +5 N·m and a passive elbow. Each branch uses one plan. The alternatives never provide data to the learned controller.

| Branch | What changes |
|---|---|
| learned | Evaluate the family equation at the new lengths. |
| fixed_term | Replace just one coefficient as described above. |
| nearest | Reuse the source equation closest in log lengths. |
| affine | Regress coefficients on the lengths with an intercept, using the same retained terms. |
| shuffled | Fit the scaling model after randomly permuting the source length labels. |
| nominal | Reuse the equation fitted to the reference body. |
| oracle | Give the same optimizer the true acceleration function. This diagnoses planning difficulty. |

Report entry, balance, overspeed, planner feasibility, and forecast accuracy separately. The forecast test checks both acceleration channels within 10% relative RMS error over 128 fresh state and torque queries per target. The evaluator generates queries only after the flights. Count overspeeds on the 272 training bodies separately. The speed threshold is a simulation diagnostic. This study makes no hardware safety claim.

## Execution and lighter review

The 16 standard runner slots are bookkeeping for the integer fixture. Each block actually contains one family, 17 source histories, eight new bodies, and 56 paired flights. CPU fitting and trajectory optimization are separate from CUDA ranking of the 41 motor commands. The shared runner enforces the GPU lock, 2 GiB CUDA allocator cap, 25-minute progress watchdog, block checkpoints, partial summaries and 90-minute limit.

The scored family seeds are 14,000,000 plus 100 times block index 0 through 15. Smoke uses 13,999,800 and timing uses 13,999,900. Pilot timing and blocks use 13,999,400 through 13,999,600 at stride 100. Other development seeds are 12,300,000 through 12,599,999. No scored family is used for development.

Require all 606,960 smoke costs identical between CPU and CUDA and the [fixture](scaling-results/cpu.json) digest to match. Recompute 87 score totals and 73 paired contrasts. The host replays only block zero including the exported model. The independent reviewer samples only block 1. Check discrete exported fields and fixture hashes exactly, each exported float to 0.00001 and each sampled rate to one percentage point. Keep discrepancies visible. No earlier studies are rerun.

The public model contains the first family's fitted scaling function, all eight target lengths, and the recorded angles and commands for the learned and fixed-term policies in order. The [evidence extractor](scaling_audit.py) reads completed checkpoints and preserves the raw exponents, maximum torque errors and paired outcomes for every family. It makes no new attempts.
