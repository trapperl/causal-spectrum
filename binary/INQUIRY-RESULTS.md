# 019–023 · What the glider learned

**The strongest result is equation discovery.** Starting with video and its own commands, the pilot recovered all the correct extra factors, with no extras, in 383 of 384 worlds whose added forces were expressible. It left all 64 unmodified worlds alone. In a separate analysis, a search across learned curves recovered the differential equation of a familiar saturation function to close approximation.

[Original design](INQUIRY.md) · [RTX 4090 returns](https://github.com/trapperl/causal-spectrum/commit/53e7f2d62eb75bb95e2911cea1b3f8473f67d345) · [Equation explorer](inquiry-lab.html)

Open the explorer locally in a browser after checkout. All 512 cases are embedded. World numbers below are one-based in the explorer. The data come from independent CPU replay, with the original 16 blocks in order. The first world saved by the runner happens to have no additional force.

## The five decisions

Each study scored 512 worlds. Gains below use percentage points and one paired standard error over 16 matched blocks. The original rule required more than two standard errors on every required gain. Interpret the many secondary comparisons as descriptive.

| Study | What happened | Decision |
| --- | --- | --- |
| [019 · Hybrid memory](../results/019-hybrid-memory/report.md) | Recall during ordinary pursuit improved the final three transitions by 0.95 ± 0.41 over passive learning. In changing worlds it spent 35.71% of commands on target, versus 38.91% for active probing with memory. | Split. Dedicated probes still help when the same physics returns. |
| [020 · Curiosity](../results/020-learned-curiosity/report.md) | The learned probe rule beat a coin by 2.49 ± 0.43 and always starting probes by 7.54 ± 0.36. Its 34.27% occupancy was close to the passive hybrid's 34.53%. Relative to that hybrid, it gained 1.25 points on returns and lost 1.77 on rapid changes. | The overall gain over never probing is inconclusive. |
| [021 · Discovery](../results/021-equation-discovery/report.md) | Eight-step accuracy within one pixel on representable additions reached 99.89%, up from 39.62% for the old model. On saturated forces, rational refinement raised accuracy from 73.34% to 96.00%. | Passed recovery, false-addition and forecasting thresholds. |
| [022 · Transfer](../results/022-structure-transfer/report.md) | With 28 new commands, transferring structure and refitting parameters scored 36.08% on representable additions. Starting cold scored 25.55%, shifting structures 7.24%, copying all numbers 1.16% and fitting the old terms 7.18%. | Transfer helped. Absolute accuracy remains low. |
| [023 · JEPA](../results/023-jepa-attachment/report.md) | Quarter-pixel accuracy at four steps rose from 32.57% to 91.58% with the attachment. The standalone model scored 91.81% and a simple readout with no neural features scored 91.90%. | The attachment helped this small JEPA. The reverse benefit was unproven. |

The dense 021 comparison performed poorly even on unchanged worlds. It tests one fixed regularization setting. The 023 host had 1,009,088 trainable weights and just 40 updates per block. No language model was tested.

## What the equations look like

Only extra terms in the velocity update are shown. X and Y are angles, measured as pixel coordinates times π/16. Vector coefficients give the effects on horizontal and vertical velocity.

**World 002** selected the joint effect below from 536 candidates.

$$
\Delta v = (-0.1258,-0.2522)\cos(3X+2Y)\, v_x a_x
$$

The hidden coefficient was (−0.1222, −0.2445). The extra push changes sign if the horizontal motor command reverses or the horizontal velocity reverses. It disappears when either is zero. The learned model hit 16 of 16 independent eight-step forecasts. The old model hit eight.

**World 003** selected $z=\cos(X+3Y)$. The learner could use waves, multiplication and a rational response. It had no hyperbolic tangent operator. The simulator applied $(0.3136,-0.4885)\tanh(4z)$. The fitted response was

$$
R(z)=\frac{(1.2758,-1.9748)z+(0.8233,-1.2879)z^3}{1+5.6569z^2}.
$$

The original fit hit one of 16 forecasts, sparse discovery hit 11 and refinement hit 16. Across all 64 saturation worlds, the corresponding counts were 163, 751 and 983 out of 1,024.

**World 197** shows why forecasting alone cannot certify a discovery. The pilot recovered $\sin(3Y)$ but also retained two weak, unnecessary terms and chose an unnecessary refinement. It still hit every forecast. **World 484** shows a different failure. The pilot chose $\sin(5X)$ in place of the underlying $\sin(2X)$, skipped refinement and hit only six of 16.

## Exploratory follow-up · Can one law explain many learned curves?

This analysis happened after the five experiments were specified. It leaves their scores unchanged. The model never received the simulator's equation as a search candidate. We supplied both the single-world grammar and a second family of possible differential equations. The discovery is a rediscovery of known mathematics inside a synthetic benchmark.

1. Use every accepted rational response in blocks 0–7, including the false positive. Take the dot product of its output with the learned vector at $z=1$ and divide by that vector's squared length to obtain a scalar curve with $y(1)=1$. This removes the world's direction and scale.
2. Search the 55 possible right-hand sides containing one or two distinct monomials in $z,y$ with total degree at most three. Regress the curve against integrals of those monomials on 257 points, starting at $y(0)=0$. No force labels or hidden coefficients enter the fit.
3. Integrate the selected equation from the origin without further observations. Compare against the 31 learned refinements in blocks 8–15 and the normalized simulator response. These 31 curves describe selected fits. They exclude the missed saturation case.

The first, pooled fit found $y'=3.0983-4.5173z$ on the positive half-domain. Its root mean squared error against the 31 curves was 0.0794, versus 0.3635 for the straight line. After inspecting that fit and the outlying response, we tried the pointwise median of the 33 training curves. This was a post hoc choice. We kept both results and froze both equations for the fresh test below.

The median search selected a constant and the square of the response itself.

$$
\frac{dy}{dz}\approx 3.967159-3.999764y^2,\qquad y(0)=0.
$$

For $y'=a-by^2$ the solution through zero is $y=\sqrt{a/b}\tanh(\sqrt{ab}\,z)$. Substituting the fitted coefficients gives

$$
y(z)\approx 0.995916\tanh(3.983428z).
$$

The search identified the derivative terms. The closed form follows analytically. The hidden normalized response was $\tanh(4z)/\tanh(4)$. The median fit's root mean squared error was 0.0278 against the other learned curves and 0.00477 against the hidden function on the positive grid, with maximum absolute deviation 0.00549. This is an approximation on a bounded interval. No claim of unique recovery or extrapolation follows.

### Fresh CPU check

[New block scores](inquiry-results/fresh.json) · [Discovery code](distill_inquiry.py) · [Independent test](check_distilled.py)

Both frozen solutions were integrated numerically, then extended by odd symmetry as implied by the original fractions. On 512 new worlds using bases 2075000 through 2076500 in steps of 100, each model fitted the local wave and coefficient from its own images. It could apply its single shared curve to a bounded factor using the same discovery validation thresholds as 021. The individually fitted comparator repeated the full rational search. No new GPU job or fitting to these test scores was involved.

| Eight-step forecasts within one pixel | Saturation, 64 worlds | Other 448 worlds |
| --- | ---: | ---: |
| Sparse | 748 / 1,024 | 7,162 / 7,168 |
| Pooled differential equation | 946 / 1,024 | 7,162 / 7,168 |
| Individually fitted fraction | 980 / 1,024 | 7,162 / 7,168 |
| Median differential equation | 990 / 1,024 | 7,162 / 7,168 |

The shared median equation gained 23.63 ± 1.97 points over the sparse learner and 4.30 ± 1.16 over the pooled fit on saturation. Its 0.98 ± 0.99 point difference from individual rational fits was inconclusive. A reusable response achieved comparable accuracy in this sample. The generator stayed the same, so the next test should vary the shape and steepness without telling the learner which family generated a world.

## Cost and verification

Each request ran under its own GPU lock. CPU did the learning, including JEPA training. The RTX 4090 evaluated the lookahead plans. The elapsed column includes smoke and timing. Fitting and planning columns cover the final 16 blocks across all controls, so they measure experimental workload. They do not isolate production inference latency.

| Study | Elapsed | CPU fitting | CUDA planning including transfer | Peak GPU reserved | Peak host |
| --- | ---: | ---: | ---: | ---: | ---: |
| 019 | 20.79 s | 3.68 s | 5.54 s | 24 MiB | 814 MiB |
| 020 | 37.37 s | 7.37 s | 12.29 s | 26 MiB | 815 MiB |
| 021 | 16.05 s | 6.32 s | 2.17 s | 6 MiB | 846 MiB |
| 022 | 15.13 s | 6.33 s | 2.04 s | 6 MiB | 845 MiB |
| 023 | 31.25 s | 14.92 s | 2.44 s | 6 MiB | 979 MiB |

Total measured time across the requests was 120.59 seconds, excluding queue, review and separate verification. All 41 tests passed on the GPU machine. Smoke compared 7,385,000 integer costs exactly across CPU and CUDA. A separate CPU environment replayed every block from the [pinned revision](https://github.com/trapperl/causal-spectrum/commit/cfdc1c9900b079d2ef85d2c49812e56d1571fc74). All 2,656 score counts, denominators, fixture digests, rates and 137 paired summaries matched. The first four saved models reproduced exactly. The largest absolute difference in 023 was 0.00000253, within the 0.00001 tolerance.

To check the reports, reproduce all blocks and rebuild the explorer, then reproduce the exploratory results from the published recording, run from the repository root.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python binary/record_inquiry.py --all --out runs/verified-inquiry.html
python binary/distill_inquiry.py
python binary/check_distilled.py
python -m unittest discover -s binary -p 'test_*inquiry*.py' -v
~~~
