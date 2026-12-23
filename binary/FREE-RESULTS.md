# A double pendulum swung up using equations learned from isolated observations

[Study plan](FREE.md) · [Replay file](swing-lab.html) · [Earlier results](PEND-RESULTS.md) · [Independent checks](free-results/review.json)

**The controller succeeded in 245 of 256 simulated trials (95.70%) without a demonstration.** A single motor at the shoulder swung both rods from rest below the pivot, caught them upright and held them for two seconds. All 128 undisturbed trials succeeded. With a surprise shove halfway through the swing, 117 of 128 succeeded. There was no reset during a trial.

The strongest control result was that giving the same planner the true accelerations yielded just one additional success. The largest limitation was access to training data. We could reset the simulator to arbitrary angles and speeds, including near upright. A physical machine would have to collect data under much tighter constraints.

## 057 · From an equation to a swing

[Control report](../results/057-swing-without-demo/report.md) · [Learned equation, plan and feedback gains](../results/057-swing-without-demo/model.json) · [Planner](FREE-PLAN.md)

For each of 64 bodies the learner received 2,304 independent one-step observations, with motor commands and noisy measurements of both angles and rates. No two steps had to form a sequence. The learner fitted a pair of acceleration equations using the 056 procedure. A numerical optimizer used that fitted function to construct a trajectory and motor commands from the hanging state to the upright goal. It then computed how to correct departures from that plan.

The planner was given the endpoints, duration, a generic oscillating initial guess, a motion integration rule, motor limits, a feedback objective and optimization algorithms. It received no example of a successful swing. It planned once before seeing any disturbance. Four trials per body shared a plan, with new noise and with a shove on two of the four.

| Test | Learned | Coarse | Swapped | True physics | Fixed launch | Cut motor at hold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Upright at handoff | 95.70% | 94.92% | 32.03% | 96.09% | 15.62% | 95.70% |
| Settled | 95.70% | 94.92% | 29.30% | 96.09% | 3.91% | 0.00% |
| Clean | 100.00% | 99.22% | 29.69% | 100.00% | 7.81% | 0.00% |
| Shove | 91.41% | 90.62% | 28.91% | 92.19% | 0.00% | 0.00% |
| At least 3 of 4 | 95.31% | 96.88% | 28.12% | 95.31% | 0.00% | 0.00% |
| Speed violation | 0.78% | 1.17% | 22.27% | 0.78% | 1.56% | 0.78% |

The first two rows use all 256 trials. Clean and shove each use 128. The repeatability row counts distinct bodies. Every body settled at least once, and 61 of 64 succeeded at least three times. At 3.2 seconds the controller had to be within 0.35 rad of vertical on both rods. It had to maintain that bound until 5.2 seconds and stay within 0.08 rad over the last 50 readings.

- **Feedback mattered.** Rounding and playing the planned commands with no corrections during launch, then restoring feedback for balance, succeeded in only 10 trials. Swapping in another body's learned controller settled 75 trials. Turning off the motor at handoff settled none.
- **The true dynamics comparator settled 246 trials.** The learned controller differed by −0.39 ± 0.39 percentage points. This experiment could not distinguish their performance statistically. It does not establish equivalence.
- **The result survived noisier probes.** The default identification measurements had 20 times lower noise standard deviation than live feedback. Using live-level noise for training as well settled 243 trials, a difference of 0.78 ± 0.78 points from the default. Exact prediction accuracy was much more sensitive to noise in 056.
- **The earlier swing benchmark used a different setup.** Study 050 supplied an optimized motion. Here the optimizer had more launch time, different training observations and a different planning problem. The change in score cannot be attributed to removing the demonstration alone.

## 058 · How much transferred?

[Geometry report](../results/058-transfer-equations/report.md) · [Example before and after](../results/058-transfer-equations/model.json)

On 64 more bodies, both rods became 15–30% longer or both became 15–30% shorter. Payload and friction stayed fixed. The learner received no length readings. We tested the old equation unchanged, the old terms with new coefficients, and a fresh search for both the terms and the coefficients.

| Test | Refitted | Frozen | Fresh fit | Swapped | True physics |
| --- | ---: | ---: | ---: | ---: | ---: |
| Settled | 75.00% | 3.91% | 75.00% | 11.72% | 76.56% |
| Clean | 77.34% | 4.69% | 77.34% | 12.50% | 78.12% |
| Shove | 72.66% | 3.12% | 72.66% | 10.94% | 75.00% |
| Longer | 64.06% | 7.81% | 64.06% | 17.19% | 66.41% |
| Shorter | 85.94% | 0.00% | 85.94% | 6.25% | 86.72% |
| At least 3 of 4 | 75.00% | 4.69% | 75.00% | 10.94% | 75.00% |
| Acceleration within 10% | 100.00% | 0.00% | 100.00% | 3.12% | 100.00% |

**The unchanged equation failed the transfer test.** It settled 10 of 256 trials. Keeping the learned terms and fitting new coefficients from 160 one-step observations raised that to 192. Those observations span 3.2 seconds of simulated motion, excluding resets. A fresh search with the same data tied the refit on every block's scores. Both methods used all 160 observations for the final coefficient fit. We found no advantage for reusing the terms at this budget.

Longer rods were harder. Refitting settled 64.06% on longer rods and 85.94% on shorter rods. Even with the true acceleration function, the same optimizer and controller managed 66.41% on longer rods. That points to a limit in the planning or execution setup as well as the need to update the model.

## 054 · Could it discover the factor of two on its own?

[Ratio report](../results/054-mine-relations/report.md) · [First proposal list](../results/054-mine-relations/model.json) · [Exact evaluation](FREE-LAWS.md)

**Yes, in all 16 independent searches.** In 051 we noticed a two-to-one ratio by inspecting a pair of coefficients. The 054 miner was given anonymous columns from 64 separately fitted equations per block. It considered 1,953 possible column pairs and a supplied family of small signed fractions. The evaluator alone checked the specific previous observation. The miner received neither that pair nor its expected answer.

| Test | Pooled | Single | Shuffled | Dense | No penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact among top 16 | 100.00% | 60.94% | 48.44% | 87.50% | 91.41% |
| Replication on fresh fits | 94.79% | 65.94% | 83.45% | 83.17% | 95.23% |
| Exact ratios found | 96.75% | 81.75% | 5.25% | 90.00% | 99.25% |
| Nonunit ratios found | 93.75% | 75.00% | 0.00% | 86.54% | 98.56% |
| Independent constraints found | 95.67% | 96.63% | 10.10% | 97.60% | 98.56% |
| 2 to 1 ratio found | 100.00% | 87.50% | 0.00% | 100.00% | 100.00% |

There are 25 exact relationships in the search family, representing 13 independent constraints. The simulator's rational coefficient expressions let the evaluator check identities exactly after a proposal was made. All 256 top-16 positions across the repeated searches were correct. These positions contain repeated relationships. The broader threshold rule accepted 403 claims, of which 387 were true and 16 false (96.03% precision). It recovered 387 of 400 opportunities for true relationships (96.75% recall). The threshold and top-16 rules answer different questions.

## What the fitted numbers tell us

The following interpretation is **exploratory**. We inspected the two independent review blocks for 054 and 056 after the code and evaluation criteria were fixed. These are additional calculations on the samples already required for verification.

In the 054 sample the miner accepted two simple relationships among the shoulder coefficients on $v^2\sin r$, $vw\sin r$ and $w^2\sin r$. Here $v$ is shoulder speed, $w$ is elbow speed relative to the first rod and $r$ is the relative elbow angle. The coefficient of the first term equaled that of the third, and the second was twice the third. These proposals ranked 24th and 13th respectively. Both passed the fixed acceptance threshold. Only one made the top 16.

That suggests a physical reading. The model had three separate terms available, but their relative weights let us write

$$
(v^2 + 2vw + w^2)\sin r=(v+w)^2\sin r.
$$

The quantity $v+w$ is the second rod's absolute angular velocity. The algorithm found the coefficient relationships. We supplied the algebraic simplification and its interpretation.

**A second clue ties the numerator to the denominator.** The ninth proposal in the sample says that the coefficient of $v^2\cos r\sin r$ in the shoulder numerator is the negative of the coefficient of $\cos^2 r$ in the shared denominator. It survives changing to the 056 basis because $\cos r\sin r=\sin(2r)/2$ and $\cos^2 r=(1+\cos(2r))/2$. Normalizing the constant in the denominator scales both coefficients equally.

### Independent check with a different equation search

The 056 learner received no coefficient relationships. It learned both patterns again in a larger vocabulary. The first fitted shoulder numerator in review block 3 contained

$$
(0.540265v^2+1.080600vw+0.540251w^2)\sin r
+0.429858v^2\sin(2r).
$$

Its fitted denominator was $1-0.429881\cos(2r)$. In this example the two coefficients predicted to be opposites differed in magnitude by about 0.000023.

| Relative tolerance | Both 1:2:1 ratios pass | Opposite second harmonic coefficients pass |
|---|---:|---:|
| 0.1% | 64/64 | 64/64 |
| 0.01% | 22/64 | 38/64 |

The sample contained 32 standard bodies and 32 bodies with changed lengths. The first column of counts requires both $c_{v^2}/c_{w^2}$ near one and $c_{vw}/c_{w^2}$ near two. The second requires the correct denominator frequency and the indicated ratio near −1. These are findings in one sampled block. No claim about the other 15 blocks follows from these counts.

<details>
<summary>Why these identities hold in the simulator</summary>

Use the [simulator's notation](PEND-DISCOVER.md) with $A,D$ for the two inertia terms, $h$ for the coupling magnitude and $k=h\cos r$. The shoulder acceleration is $(DS-(D+k)T)/(AD-k^2)$. The quadratic velocity pieces of $S$ and $T$ are $h(2vw+w^2)\sin r$ and $-hv^2\sin r$. Substitution makes the quadratic part of the shoulder acceleration

$$
\frac{Dh(v+w)^2\sin r+(h^2/2)v^2\sin(2r)}
     {AD-h^2/2-(h^2/2)\cos(2r)}.
$$

This verifies both patterns for any positive rod lengths in this family. The derivation is our check against the generator. The fitted model did not receive it.

</details>

## 055 · Did the learner choose better experiments?

[Experiment design report](../results/055-design-probes/report.md)

A fresh initial fit was weak at predicting what velocity alone contributes to acceleration at a folded elbow. We supplied the goal of reducing uncertainty in that quantity. The learner chose 64 more one-step probes, each from a menu of 32 possible resets. It selected the probes before receiving their measurements. The comparison methods had the same additional observation budget except for the initial fit, which received no new data.

| Test | Targeted | Random | Slow | Fastest | Leverage | Initial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Velocity within 10% | 96.88% | 56.45% | 25.39% | 79.30% | 94.34% | 24.02% |
| Velocity within 5% | 58.01% | 13.77% | 2.73% | 27.93% | 45.51% | 2.73% |
| Ordinary angles within 10% | 99.80% | 99.71% | 99.02% | 99.90% | 100.00% | 97.75% |
| Exact numerator terms | 92.38% | 88.18% | 83.50% | 89.26% | 94.04% | 77.54% |
| Relations confirmed | 94.51% | 93.18% | 85.80% | 94.53% | 96.47% | 85.27% |

The targeted method passed the 10% test on 992 of 1,024 bodies, gaining 40.43 ± 1.50 points over random sampling. Selecting the fastest available starts did less well. A more general design based on statistical leverage came close, trailing by 2.54 ± 0.64 points. At 5% tolerance the targeted advantage over leverage rose to 12.50 ± 2.21 points. Leverage confirmed more of the proposed relationships. The best experiment depended on the question.

## 056 · Could a broader equation search still find the physics?

[Equation report](../results/056-discover-equations/report.md) · [Search space and assumptions](FREE-FIT.md) · [Example fitted model](../results/056-discover-equations/model.json)

The learner generated 87 possible functions for each acceleration and tried 13 denominator choices. We supplied periodicity, reflection symmetry, a linear torque effect, up to quadratic dependence on velocity and a common denominator. Each body had its own independent fit. The system did not receive the true equation, the 054 ratios, the gravitational constant or any chosen denominator frequency.

| Test | Sparse | Dense | Unit divisor | Noisy |
| --- | ---: | ---: | ---: | ---: |
| Acceleration at 0.1% | 100.00% | 100.00% | 0.00% | 6.05% |
| Velocity effect at 0.1% | 100.00% | 100.00% | 0.00% | 6.93% |
| Acceleration at 0.01% | 75.59% | 0.00% | 0.00% | 0.00% |
| Exact numerator terms | 99.80% | 0.00% | 0.00% | 99.71% |
| Denominator recovered | 100.00% | 100.00% | 0.00% | 94.53% |
| 12-step angle prediction | 100.00% | 99.98% | 0.09% | 58.15% |
| Tighter 12-step test | 90.09% | 33.28% | 0.00% | 1.48% |

The sparse fit recovered exactly which of the 174 numerator coefficients were nonzero on 1,022 of 1,024 systems. Both sparse and dense fits passed the 0.1% relative error test on both acceleration channels on every system with precise measurements. At 0.01% the difference was clear. The rollout rows measure whether both angle errors were at most 0.002 rad and 0.0002 rad respectively after 12 steps. The tests used fresh inputs. The accuracy at high precision depends strongly on sensor quality.

## Timing and verification

| Report | Measure | Method | Comparison | Difference, pp ± SE | Compute |
| --- | ---: | ---: | ---: | ---: | ---: |
| [054 · Mine coefficient ratios](../results/054-mine-relations/report.md) | Correct among the top 16 | Across bodies 100.00% | Single body 60.94% | +39.06 ± 3.63 | 2.44 s |
| [055 · Choose a probe](../results/055-design-probes/report.md) | Velocity effect within 10% | Targeted 96.88% | Random 56.45% | +40.43 ± 1.50 | 7.77 s |
| [056 · Find equations](../results/056-discover-equations/report.md) | All numerator terms correct | Sparse 99.80% | Dense 0.00% | +99.80 ± 0.13 | 14.38 s |
| [057 · Plan a swing](../results/057-swing-without-demo/report.md) | Swung up and settled | Learned feedback 95.70% | Fixed launch 3.91% | +91.80 ± 1.68 | 35.84 s |
| [058 · Change the rods](../results/058-transfer-equations/report.md) | Swung up and settled | Refitted 75.00% | Unchanged 3.91% | +71.09 ± 4.97 | 56.92 s |

Differences are percentage points ± one paired standard error over 16 blocks. An effect must exceed two standard errors to support a comparison. The analysis is exploratory with no multiple-testing adjustment. Open each report for the full set of controls and decision rules.

- [Source revision](https://github.com/trapperl/causal-spectrum/commit/7ed01f4d68e6256d460dbd976a3af827c3f3e265) · [Run requests](https://github.com/trapperl/causal-spectrum/commit/1dfbad41c174334e7a16f8e21bd6c6b6c5bd4ebf) · [Returned reports](https://github.com/trapperl/causal-spectrum/commit/430417861b52bd45dcb4a1b9a5de05a71cb600d5)
- All five jobs together took 117.35 seconds of scored computation and 147.44 seconds of summed elapsed time from smoke through the runs. These times include the comparisons. They exclude queueing, reporting and independent verification. CPU code handled equation fitting, trajectory optimization and simulation. The RTX 4090 ranked candidates. Peak reserved CUDA memory was 26 MiB, with a peak host process of about 848 MiB.
- The host reported 27 tests passed, including CUDA, and 1,784,656 matching CPU and CUDA integer costs in smoke tests. Independent checks covered source and model digests, counts, rates and 246 paired comparisons. Claude replayed only block zero and reproduced each model and all sampled scores. Our second review sampled blocks 4, 11, 3, 10 and 2 respectively. All 297 scores matched exactly. Combined coverage was **10 of 80 blocks**, with no prior studies replayed.
- The [viewer](swing-lab.html) shows all 32 trials in the two control review blocks, including failures. The amber outline is the learner's planned trajectory. The probe comparison uses the first sampled body in 055. The replay checks cover every recorded simulator transition before display rounding. Each arm angle is stored to 0.0001 rad and the discrete torques are lossless.
- [Recording and checks](record_swing.py) · [Additional analysis](swing_audit.py) · [Review data](free-results/review.json). To rebuild the page from the repository root, the following command uses just the preselected 055, 057 and 058 samples. The optional review flag covers all five samples.

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python binary/record_swing.py --out runs/swing-replay.html
~~~

## Next test

Remove the ability to reset to arbitrary states. Give the agent one hanging pendulum and a fixed budget of continuous motor interaction. Measure the amount of motion needed before the first successful swing, including failed attempts. Compare choosing informative movements with random exploration, then change the rods without warning. That would test whether the agent can collect the evidence it currently receives from an unusually capable simulator.
