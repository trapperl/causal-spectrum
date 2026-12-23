# From discovering a law to balancing a double pendulum

[Three batches and decision rules](TRIO.md) · [Independent sample checks](trio-results/review.json) · [Offline replay](balance-lab.html)

**A controller with one motor learned enough about the simulated pendulum to keep both links upright.** With the original payload it settled in 511 of 512 undisturbed trials and 386 of 512 trials with a shove. When the payload changed, a controller using fixed average parameters did better than the old fit. The next question is whether the controller can recognize that change and adapt before it falls.

## 044 · Balance with one motor

[Study report](../results/044-double-pendulum/report.md) · [Experiment design](TRIO-BALANCE.md) · [Feedback controller](trio_balance.py)

The controller used 1.6 seconds of noisy motion from the hanging position to estimate payload and friction at both joints. The simulator then placed both links close to upright. Every 20 ms the controller picked one of 41 shoulder torques between −5 and +5 N·m. The elbow was passive. The mechanical equations, objective and Riccati control algorithm were supplied. This tests calibration and feedback in simulation. Swing-up from hanging and real hardware remain open.

**Balance** required each link to stay within 0.35 rad of vertical for four seconds. The fitted controller achieved this on 1,736 of 2,048 trials (84.77%). **Settling** also required both links within 0.08 rad over the final 50 readings. A shove at two seconds added an unexpected velocity change to each joint. Falls before the shove count as failures.

| Payload and disturbance | Fitted stops | Fitted | Nominal | Other fit | Motor off | True parameters | Fitted minus nominal, pp ± SE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original · undisturbed | 511/512 | 99.80% | 92.77% | 83.79% | 0.00% | 99.80% | +7.03 ± 1.47 |
| Original · shove | 386/512 | 75.39% | 65.04% | 56.25% | 0.00% | 76.17% | +10.35 ± 1.33 |
| Changed · undisturbed | 485/512 | 94.73% | 99.61% | 87.70% | 0.00% | 100.00% | -4.88 ± 1.18 |
| Changed · shove | 349/512 | 68.16% | 73.44% | 60.74% | 0.00% | 76.17% | -5.27 ± 0.89 |

The nominal model used a 0.45 kg payload. The change in 044 shifted loads by 0.25 kg in a direction that concentrates the resulting distribution near nominal. This matters for the comparison. Under the original load, the gap to the true-parameter controller after a shove was only −0.78 ± 0.53 percentage points. The torque limit, sensor noise and controller design deserve investigation alongside estimation quality.

The [recording](balance-lab.html) uses the first two examples per condition in independent review block 9. Download the HTML and open it locally to use the controls. Each comparison has the same initial state, disturbance and sensor noise. Trial numbers are one-based within this block.

- **Trial 12** shows recovery with the original payload. **Trial 14** defeats even the true-parameter controller.
- **Trial 8** shows the advantage of fitting the original load. **Trial 7** shows the opposite result after a payload change.
- Switch the comparison to motor off, then use the time slider to see how quickly instability grows. The display freezes each controller at its first excessive tilt.

## Math discovery

| Experiment | Finding | What the controls tell us |
|---|---|---|
| [035 · Shifted decay](../results/035-shifted-decay/report.md) | Search recovered the rate, shape and future behavior together on **75.59%**. | The [determinant formula derived from 030](FAMILY.md) applied to an estimated map reached **99.12%**. Omitting the cross term gave 1.32%. Assuming conservation gave zero. |
| [036 · Quartic laws](../results/036-quartic-laws/report.md) | The full search proposed **2,048 of 2,048** certified equations. Every edited multiplier failed. | Trying eight integer scales gave 32.37%. Restricting the basis to quadratics gave zero. The full search used 64 scales, a supplied multiplier grid and noiseless selection pairs. |
| [037 · Finding a limit](../results/037-challenge-law/report.md) | Choosing a test by the learned quadratic detected a hidden stop and retained the valid twin **39.60%** of the time. Random directions scored 16.16%. | Maximizing predicted movement did slightly better at 40.14%. One active trial missed most violations. All methods retained every valid twin. |

### What information did 036 actually recover?

**Exploratory analysis.** The 2,048 trials contained **884 distinct maps**. We asked whether their proposed quartics could be written as quadratics after changing a single coordinate. The [simplifier](unwarp_laws.py) tries either axis. For the second coordinate, test

$$
P(x,y)=A x^2 + B x(y+\lambda x^2)+C(y+\lambda x^2)^2.
$$

The coefficient of $x^2y$ must equal $2C\lambda$. When $C$ is nonzero the ratio determines a candidate shift. Check all twelve coefficients exactly and require one unambiguous direction. The simplifier used the fitted polynomial before comparing its answer to the simulator's hidden transformation.

It recovered the correct direction and shift on **all 884 distinct maps**. The learner found the polynomial within its supplied vocabulary. We supplied the family of candidate coordinate changes afterward. This result demonstrates recoverable structure within a controlled experiment, without a claim of mathematical novelty.

**A stress test on 128 fresh systems** used seed 5500300, the same search and matched random draws. It varied one condition at a time. [Counts and configuration](trio-results/coordinates.json)

| Condition | Exact equations | Correct coordinate shifts |
|---|---:|---:|
| Original settings | 128 | 128 |
| Stronger distortion, absolute shear parameter 3 in place of 1 or 2 | 99 | 113 |
| Add noise with standard deviation 0.001 to the selection pairs | 113 | 115 |
| Increase fitting noise tenfold to 0.001 and retain clean selection pairs | 128 | 128 |

A correct shift alone can coexist with a wrong rate or equation. Stronger distortion and noisy selection both expose limits to the perfect main score. This single follow-up panel is descriptive.

## Embodiment beyond balance

| Experiment | Finding | Limit |
|---|---|---|
| [038 · Coupled arm](../results/038-coupled-arm/report.md) | The fitted two-joint arm stopped on target **84.77%** of the time. Nominal dynamics achieved 17.77% and removing coupling gave 0.34%. | The true-parameter planner reached 90.33%. All use the same limited plan templates. |
| [039 · Midcourse correction](../results/039-midcourse-recovery/report.md) | One fresh observation and replan restored **67.58%** of disturbed stops. The original plan and stale observation both scored zero. | Clean trials scored 83.98% with replanning and 85.55% without it. That difference was inconclusive. |
| [040 · Competing probes](../results/040-competing-probes/report.md) | Choosing a test for the relevant joint identified the correct candidate **95.65%** of the time versus 90.62% for total sensitivity. | The gain was 9.86 ± 0.82 points for bent arms and 0.20 ± 0.13 at a right angle. The geometry was deliberately varied after a development check. |

040 gives a concrete use for the project's comparison of quadratic forms. In [034](BATCH-RESULTS.md) the directional and total sensitivity choices tied. A second joint allows an action to reveal one friction coefficient while revealing little about the other.

## World-model integration

The integration experiments use the single-link simulator and the four plans from 031 for the neural comparisons. They do not drive the two-link pendulum in 044. [Adapter, inputs and calibration](TRIO-WORLD.md)

| Experiment | Finding | Decision |
|---|---|---|
| [041 · Memory check](../results/041-decay-memory/report.md) | Return recognition reached **95.56%** with the free swing versus 84.38% with the brief trial alone. | Adding the decay statistic to the same motion readings left every block score unchanged. No measurable stop-rate gain over the brief check. |
| [042 · Choosing a correction](../results/042-predictive-trust/report.md) | Within 0.005 rad, the selector achieved **89.99%** against physics at 78.61% and always applying the JEPA correction at 78.91%. | The simpler correction trained on sensor readings reached 93.63%. It also did better on unfamiliar loads. |
| [043 · Integrated control](../results/043-integrated-control/report.md) | The full selector reached **93.63%** versus 87.73% standalone and 90.00% without memory. | Replacing the JEPA features with sensor readings raised accuracy to **95.63%**. Action selection was effectively tied at 99.38% and 99.40%. |

In 043 the neural selector chose memory for 37.65% of arms. The selector using a sensor-only correction beat it by 2.00 ± 0.51 percentage points overall and 4.10 ± 0.98 on shifted loads. These results favor testing an inexpensive sensor-based correction first. They give no basis for a general claim about JEPA on other tasks.

## Verification and cost

[Code revision](https://github.com/trapperl/causal-spectrum/commit/88c6212ce97470f43b618191bca68f571a614ad8) · [Queue](https://github.com/trapperl/causal-spectrum/commit/e634ba30c66e06e1754c2b6f8a80c19631bc8b16) · [Returned results](https://github.com/trapperl/causal-spectrum/commit/f490c713c43502e35c38f51b7cf88729358022dd)

- Ten runs completed 160 blocks and 20,480 primary systems plus matched comparisons. Each reported difference uses 16 independent block means. The decision threshold was twice the paired standard error, without a multiple-testing adjustment.
- All 29 new tests passed on the 4090 host including CUDA. All 719,344 smoke comparisons matched. Simulation and fitting used the CPU. CUDA ranked candidates. Summed elapsed time from smoke was 53.63 seconds, including 20.97 seconds of timed block work. Peak reported use was 836.9 MiB of host memory and 24 MiB reserved by CUDA. These figures exclude review, queue delays and post-run analysis.
- Claude replayed block zero and checked each model export. Independent CPU review replayed a different predetermined block per study. In total **20 of 160 blocks** were replayed. All 395 independently sampled score counts agreed. The review also checked all 319 paired summaries without refitting the remaining blocks.
- For 036, every primary and control proposal and its altered multiplier was checked by exact interpolation and [coefficient expansion](trio_polynomial.py). The score audit is separate from the exploratory simplification and stress tests.

To reproduce the independent review, use the branch with these results and an unused output path. Running the first command without the review flag checks all summaries and replays only the pendulum sample.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python binary/record_balance.py --review --out runs/reviewed-balance.html
python binary/unwarp_laws.py
python binary/test_unwarp_laws.py -v
python binary/test_balance_viewer.py -v
~~~

**Next experiment.** Test whether recent observations can detect a change in load during balance. Compare a frozen fit, nominal control, refitting and a selector with equal sensor access. Include a load-change schedule that preserves the original payload distribution and report false alarms on unchanged trials. A separate swing-up test can then measure capture and subsequent balancing independently.
