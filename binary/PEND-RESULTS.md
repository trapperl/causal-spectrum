# How much physics can a double pendulum teach us?

[Study plan](PENDULUM.md) · [Previous results](TRIO-RESULTS.md) · [Replay file](flight-lab.html) · [Review samples](pend-results/review.json)

**The model can infer useful structure from motion.** Given a list of possible terms, it recovered the exact set in both nonlinear acceleration equations on 1,876 of 2,048 simulated pendulums. In a separate test with no mechanical equations, it learned a local motion model that a feedback controller used to settle 1,740 of 2,048 trials. The best evidence for what it learned comes from isolating individual effects and changing the world.

## 051 · Which parts of the equation did it find?

[Design](PEND-DISCOVER.md) · [Report](../results/051-discover-dynamics/report.md) · [One fitted equation](../results/051-discover-dynamics/model.json)

Each pendulum supplied 512 noisy transitions for fitting and 128 for selecting a law. We provided the state coordinates, sample period, 30 candidate functions, a choice of shared denominators and a preference for fewer terms. The learner selected terms and fitted their coefficients separately for each pendulum. The true parameters were hidden.

| Test | Sparse | Dense | No denominator | Cubic | Known terms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stronger torques | 100.00% | 100.00% | 0.00% | 0.00% | 100.00% |
| Folded elbow | 99.71% | 99.61% | 0.00% | 0.00% | 99.71% |
| Gravity alone | 100.00% | 100.00% | 0.00% | 0.00% | 100.00% |
| Effect of torque | 97.71% | 97.31% | 0.00% | 0.00% | 97.85% |
| Effect of velocity | 50.24% | 21.83% | 0.00% | 0.00% | 50.88% |
| Exact numerator terms | 91.60% | 0.00% | 0.00% | — | — |
| Denominator recovered | 100.00% | 100.00% | 0.00% | — | — |

Each of the first five rows gives the fraction of systems where **both** joint accelerations pass the error test. Each channel must have root mean square error no greater than 10% of its true root mean square over 64 held-out states. Structure uses a different test. The first structural score requires every nonzero numerator position to match the simulator's chosen representation. The second allows an absolute error of 0.05 on each denominator coefficient. Equivalent trigonometric expressions can have different term sets.

**The denominator mattered.** Removing the shared denominator or using a generic cubic model dropped every forecast pass rate to zero. Even the dense model, which kept irrelevant terms, predicted total acceleration well when it could fit the denominator. The result depends substantially on the mathematical choices we offered.

**A weak component is easy to miss.** On folded elbows, subtracting the zero-speed response at zero torque isolated the contribution of velocity, including drag. Only 1,029 systems passed that test. Even supplying the correct terms gave 50.88%. The next test should improve estimation of those smaller effects and measure them directly.

### A factor of two emerged in the fitted weights

In the shoulder acceleration numerator, let $v$ and $w$ be the two joint speeds and $r$ the relative elbow angle. The simulator contains the combination

$$
h(2vw+w^2)\sin r
$$

up to a common scale. The two functions $vw\sin r$ and $w^2\sin r$ were available separately. No constraint enforced the ratio of their coefficients. The first [exported fit](../results/051-discover-dynamics/model.json) gave $0.93095$ and $0.45142$, a ratio of $2.0623$.

Across the independently replayed block 13, the median ratio was **2.0027**. Of 128 fits, 115 fell within 10% of two. All 128 had a nonzero divisor. We chose to examine this relationship after seeing the fits. The learner estimated the weights, and we recognized and tested the relationship. This exploratory result merits a test on new systems with automatic selection of candidate relationships.

## 052 · What can it learn without the mechanical equations?

[Balance and gravity report](../results/052-blind-balance/report.md) · [Gravity protocol](PENDULUM.md#052--can-it-infer-gravity) · [Example local model](../results/052-blind-balance/model.json)

A different learner estimated all 20 coefficients mapping four measured state variables and one motor torque to the next state. Each fit used 256 short resets, totaling 20.48 seconds of simulated motion. We supplied the upright reference, state coordinates, local linear model class, control objective and feedback algorithm. The controller operated the nonlinear simulator at 50 Hz.

Starting near upright, it **settled 84.96%** of four-second trials, including 98.83% without a shove and 71.09% with a shove. A nominal model settled 79.44%, another pendulum's fit settled 67.63% and a controller given the true local dynamics settled 87.65%. For settling, both links must stay within 0.35 radians of upright throughout balance and within 0.08 radians for the last 50 readings.

### Changes in gravity without gravity labels

In 2,048 separate pairs of worlds, we kept each physical body fixed, changed gravity and fitted a new transition matrix from fresh observations in each world. We divided the magnitudes of the two matrices' angle-to-rate responses. This supplied statistic estimated the **ratio of gravities within 10% on all 2,048 pairs**, and within 2% on 1,610 pairs (78.61%). Always predicting no change passed the 10% threshold on 0.10%.

For example, the first pair in review block 5 moved from 6.764 to 13.059 m/s². The estimated factor was 1.948 versus an actual 1.931. Pairing the same body and choosing the response statistic were our decisions. This tests information in the learned model. It does not show that the system named gravity or controlled a pendulum under changing gravity.

### Absolute gravity requires a scale

We tested two ways to predict m/s² from the learned matrix. The mechanical readout uses known rod lengths and masses with an algebraic formula. A separate calibrated readout learns a linear map from 128 labeled worlds per block in the 6–11 range. It sees no geometry formula. Permuting the mechanical estimates across bodies and always predicting 9.81 provide controls.

| Test | Mechanical | Calibrated | Permuted | Fixed |
| --- | ---: | ---: | ---: | ---: |
| 6–11 m/s² | 100.00% | 100.00% | 29.98% | 41.11% |
| 3–5 m/s² | 99.32% | 99.90% | 18.16% | 0.00% |
| 12–14 m/s² | 100.00% | 100.00% | 42.09% | 0.00% |
| Both shifted ranges | 99.66% | 99.95% | 30.13% | 0.00% |
| Shifted, 2% tolerance | 64.11% | 72.31% | 8.20% | 0.00% |
| Shifted, 16 resets | 71.78% | 77.59% | 26.17% | 0.00% |

The default tolerance is 10% and the default budget is 256 resets. At that setting the calibrated readout was right on 2,047 of 2,048 shifted worlds, gaining 69.82 ± 1.05 percentage points over permutation and 99.95 ± 0.05 over a fixed estimate. Both tighter accuracy and fewer observations reveal substantial remaining errors.

## 053 · When updating a model hurts

[Transfer report](../results/053-transfer-geometry/report.md)

We changed both rod lengths by 15–30% while holding payload and joint friction fixed. The adapted estimator used an earlier local fit and 32 short trials on the new geometry. The fresh estimator used just those trials. The frozen model kept its old fit.

| Test | Adapted | Frozen | Fresh | Swapped | True model |
| --- | ---: | ---: | ---: | ---: | ---: |
| All cases | 65.67% | 68.26% | 63.33% | 42.68% | 81.79% |
| Longer | 64.16% | 78.91% | 62.11% | 51.66% | 83.50% |
| Shorter | 67.19% | 57.62% | 64.55% | 33.69% | 80.08% |
| No shove | 87.50% | 84.47% | 84.28% | 59.08% | 96.88% |
| Shove | 43.85% | 52.05% | 42.38% | 26.27% | 66.70% |

**Transfer failed the main test.** Updating beat starting fresh by 2.34 ± 0.68 points, yet lost 2.59 ± 0.97 points to the frozen model. The result changed sign by geometry. Updating gained 9.57 ± 1.37 points on shorter links and lost 14.75 ± 1.04 on longer ones. Predicted stability under ideal continuous feedback rose from 76.95% to 89.65% while actual settling fell. That diagnostic alone would have led to a poor choice.

## 045–050 · Changes of load, swing-up and recovery

[Load changes](PEND-ADAPT.md) · [Swing-up](PEND-SWING.md)

- **045–047.** Given the mechanical family, a detector that capped each reading's influence caught 98.83% of payload changes with 0.78% false alarms. Updating raised settling on changed loads from 62.60% to 79.30% in 046. Updating at every check did slightly better at 80.66%. With unfamiliar changes in 047 the adaptive controller still improved on the stale model, 75.88% versus 66.50%. When the change and shove coincided, its 56.25% did not establish a benefit over the fixed nominal model at 58.59%.
- **048–050.** A single shoulder motor swung both links up from hanging at rest. We supplied a reference trajectory optimized using known physics. The learner observed local responses on 16 training pendulums, each with 1,551 clean training transitions, then selected a model from a noisy calibration. The scored motion had no reset. In 050 the library reached the handoff at 2.8 seconds on 978 trials. Of these, 946 also held for two seconds and settled. Most failures occurred during launch. Overall settling was 46.19% compared with 36.87% for nominal feedback and 57.81% for fitting the supplied physics. With a mid-swing shove the library settled 44.04%. The 25 rad/s speed limit ended 14.94% of its trials.

## All nine reports

Each row shows one comparison. Open the individual reports for all decision criteria, controls and failure modes. Differences use percentage points ± one paired standard error over 16 blocks. The decision threshold was two standard errors. These exploratory comparisons have no multiple-testing adjustment.

| Report | Measure | Method | Comparison | Difference, pp ± SE | Compute |
| --- | ---: | ---: | ---: | ---: | ---: |
| [045 · Detect a load change](../results/045-detect-change/report.md) | Correct decision | Capped error 99.02% | Data only 85.21% | +13.82 ± 0.92 | 1.98 s |
| [046 · Update during balance](../results/046-adapt-balance/report.md) | Settled after a change | Update 79.30% | Frozen 62.60% | +16.70 ± 0.95 | 3.40 s |
| [047 · Unfamiliar changes](../results/047-transfer-update/report.md) | Settled after a change and shove | Update 56.25% | Frozen 50.39% | +5.86 ± 1.02 | 3.39 s |
| [048 · Swing from rest](../results/048-launch/report.md) | Upright at 2.8 seconds | Tracking 41.31% | Fixed launch 0.63% | +40.67 ± 0.98 | 3.56 s |
| [049 · Catch the pendulum](../results/049-capture/report.md) | Held for the first 0.4 seconds | Library 47.95% | Nominal 40.87% | +7.08 ± 0.99 | 3.99 s |
| [050 · Swing up and settle](../results/050-swing-hold/report.md) | Settled at 4.8 seconds | Library 46.19% | Fitted physics 57.81% | -11.62 ± 0.95 | 4.12 s |
| [051 · Identify nonlinear terms](../results/051-discover-dynamics/report.md) | Exact terms in both equations | Sparse 91.60% | Dense 0.00% | +91.60 ± 0.57 | 2.39 s |
| [052 · Learn local motion](../results/052-blind-balance/report.md) | Settled at 4 seconds | Learned 84.96% | Nominal 79.44% | +5.52 ± 0.44 | 5.04 s |
| [053 · Change the lengths](../results/053-transfer-geometry/report.md) | Settled at 4 seconds | Prior fit 65.67% | Fresh fit 63.33% | +2.34 ± 0.68 | 4.17 s |

### Cost and light verification

[Code revision](https://github.com/trapperl/causal-spectrum/commit/6b44941cd1f7e2f139a2bb8b5760bb17c45bf71b) · [Returned results](https://github.com/trapperl/causal-spectrum/commit/4d52e1239b88d1d5b45a015184a4645a8c56c6fb) · [Review code](study_review.py) · [Sample checks](pend-results/review.json)

- Nine runs covered 18,432 primary simulated systems, plus the separate gravity panel. Compute time across the scored blocks was 32.05 seconds. Summed elapsed time from smoke through full runs was 63.08 seconds, excluding queueing, independent review and reporting. The CPU handled simulation, fitting and control design. The RTX 4090 ranked candidate actions and models. Peak CUDA memory reserved was 24 MiB and peak host process memory was about 884 MiB.
- The host reported all 25 tests passed, including CUDA, with 5,037,008 matching CPU and CUDA integer comparisons across the smoke tests. We checked the pinned source, fixtures, model digests, counts and rates, and recomputed all 353 paired comparisons.
- Claude replayed block zero of each study and reported exact agreement on scores and saved models. Independent review replayed the other preselected block per study. All 438 independently checked scores matched exactly. Together this covered 18 of 144 blocks with no earlier experiments replayed.
- [Download the replay HTML](flight-lab.html) and open it locally. The eight illustrated trials are the first success and first miss for the featured controller in each disturbance condition of the sampled 050 and 052 blocks. The figures use all 128 systems in each respective review sample. [The recording script](record_flight.py) rebuilds the page with the command below from the repository root. It uses the sampled blocks of 050–052 only. Adding the optional review flag covers all nine samples.

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python binary/record_flight.py --out runs/pendulum-replay.html
~~~

## What to test next

Give a learner a broader vocabulary and ask it to propose coefficient relationships across training pendulums. Freeze those proposals, then test them on new geometries. Give it a limited budget to choose motions that isolate velocity effects. Finally use its own fitted nonlinear equations to plan and recover from a shove. Compare directly against the current local fit and the supplied demonstration. That would test whether a single system can take a relationship it found and make a better decision with it.
