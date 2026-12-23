# 025 · Four equations, six possible pairs

**The glider needed fewer observations to predict related motion. Pairing explains why the gains grew.** Across 16 runs, every learner added its first four equations on worlds 2, 34, 66 and 98. Each equation took two examples. What changed was the number of ways the learner could use them. Two equations give one possible pair. Four give six.

[Study design](CUMULATIVE.md) · [4090 report](../results/025-cumulative-library/report.md) · [Scores](../results/025-cumulative-library/summary.json) · [Saved library](../results/025-cumulative-library/model.json) · [Replay](cumulative-lab.html)

## Did learning accelerate?

Each learner trained from scratch in 256 successive simulated worlds. Every 32 worlds it took the same exam on separately rendered gliders. The learner saw no grades. Primary accuracy counts endpoint forecasts within 0.025 pixel after one and two probes, pooled over 28 gliders. The probe count uses a more forgiving target of 58 out of 64 forecasts within 0.05 pixel. It counts the first qualifying probe, with five for a miss after four. Every trial still collected all four probes.

| Training worlds | Panel accuracy | Mean probes required | First family | New mixtures |
|---:|---:|---:|---:|---:|
| 0 | 42.84% | 3.10 | 42.50% | 39.23% |
| 64 | 56.27% | 2.50 | 83.59% | 44.22% |
| 128 | 76.26% | 1.42 | 83.59% | 67.32% |
| 224 | 50.70% | 2.75 | 43.75% | 43.47% |
| 256 | 52.49% | 2.61 | 81.84% | 42.24% |

Over the first 64 worlds accuracy gained 13.44 percentage points. Over the next 64 it gained 19.99. The difference was **+6.55 ± 1.59 points**, positive in 14 of 16 runs. This passed the planned acceleration test. All uncertainties below are one standard error across 16 paired sequences. Individual forecasts share both worlds and libraries.

At 128 worlds the full library beat the most recent equation alone by 27.94 ± 0.87 points. Using raw curves reached 77.14%, a small advantage of 0.88 ± 0.27 points. The compressed representation met the three-point retention criterion. Across the 64 final stored equations the mean representation was 5.03 numbers, including the denominator, versus 33 per raw table. Continued learning still uses raw prototypes.

## What produced the bend in the curve?

The planned comparison on 12 unseen mixtures per run kept every learned equation and removed only the option to use two at once. At 128 worlds accuracy fell from **67.32% to 39.23%**. The full model chose a pair after two probes in 192 of 192 cases. Correct forecasts do not establish that it chose the simulator's original decomposition.

We then extended that comparison to the **entire panel** after seeing the results. The [follow-up](decompose_cumulative.py) reconstructs each library from its edit history. It reuses identical observations, individual equations, local fitting rules and test paths. Only the pair hypotheses change. These [exploratory measurements](cumulative-results/decomposition.json) reuse the same 16 sequences.

| Forecasts | At 0 | At 64 | At 128 | Second gain minus first, points |
|---|---:|---:|---:|---:|
| Full panel | 42.84% | 56.27% | 76.26% | +6.55 ± 1.59 |
| Full panel with pairs disabled | 42.84% | 54.19% | 64.77% | −0.79 ± 1.13 |
| Single shapes only, pairs allowed | 45.54% | 65.31% | 82.97% | −2.12 ± 2.07 |
| Mixtures only, pairs allowed | 39.23% | 44.22% | 67.32% | +18.12 ± 1.50 |

Turning on pairs increased the second difference by **7.34 ± 0.67 points**, positive in all 16 runs. Weighted by the exam composition, mixtures contributed +7.76 points and single shapes contributed −1.21. On the four separately scored unfamiliar gliders, every arm stayed at 30.11%. The evidence supports reuse of learned functions through a supplied pairing rule. It leaves open whether a learner can invent the rule or get faster at learning unrelated physics.

## What did the model rediscover?

In the first run, the first learned correction at world 32 and its replacement at world 256 were approximately

$$
\begin{aligned}
G_1(z)&=z(1-z^2)(2.80709-0.37091z^2-0.89165z^4),\\
G_7(z)&=z(1-z^2)(2.81193-0.37101z^2-0.97748z^4).
\end{aligned}
$$

The first one left memory at 162. The new one entered at 226. To watch this, open the downloaded replay in a browser and jump to **162** and **226**. The chart shows the 16-run mean. The four equation cards show one verified run. The [model](../results/025-cumulative-library/model.json) holds its final resumable state. The simulator uses perturbed sine waves. The learner independently fit rational approximations from a supplied family of 54 forms.

A second exploratory check compares the best individual equation with the hidden response residual by absolute cosine similarity over 1,025 equally spaced points from 0 to 30/32. The mean match to the first response went from 0.99987 at 128 to 0.62340 at 224, then back to 0.99984 at 256. The mean match to the changed response improved from 0.96867 at 128 to 0.99984 at 160. This check ignores overall scale and sign, includes interpolated inputs and uses simulator information only after training.

## The cost of adapting

All 16 learners revised an equation when the fourth response changed. Each then evicted three equations. Across 4,096 updates there were 64 initial additions, 3,731 revisions, 75 matches that retained the old coefficients, 178 skips and 48 replacements.

* On incoming worlds in the second half the live library beat the frozen one **79.84% to 62.89%**. Just the most recently matched equation reached 80.64%. Runs of 32 similar worlds reward recency.
* On the original exam at 256 the live library trailed the frozen one **52.49% to 76.26%**. The old exam favors a snapshot holding all four original responses. Live still beat the empty library by 9.65 ± 0.73 points.
* On the first two returning worlds live scored 46.78% against cold at 45.09% and frozen at 87.23%. By the final 16 it reached 83.44% against frozen at 84.98%. The learner rediscovered the old response after losing it.

A useful next experiment would keep four active slots and add a small, separately costed archive. Compare retrieval with a larger active library, a recent-only control and relearning. Randomize returns. Score the **first probe before rewriting memory** and count harmful recalls on similar but changed responses. That would distinguish remembering an equation from quickly fitting it again.

## Verification and cost

The [pinned run](../requests/025-cumulative-library.md) passed 32 tests on the 4090 machine and matched all 50,000 integer smoke costs. It completed 4,096 training worlds and used 512 separate exam worlds. The 16 blocks took 13.23 seconds, about 310 training worlds per second. Including smoke the total was 17.33 seconds. CPU fitting, updates and scoring took 11.07 seconds. CUDA planning took 0.60 seconds. Simulation and other work took 1.57 seconds. Peak memory was 176 MiB CUDA reserved and 847 MiB host. These costs describe a small, structured, one-dimensional simulator.

A separate CPU replay reproduced all 5,248 score cells, 239 paired summaries, fixture digests and every exported model value exactly. To reproduce from the repository root, use fresh output paths under runs.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p runs
python -m unittest discover -s binary -p 'test_*cumulative*.py' -v
python binary/record_cumulative.py --all --out runs/cumulative.html
python binary/decompose_cumulative.py > runs/decomposition.json
~~~

The local playback test uses Node if available. The full GPU test needs CUDA. The [recorder](record_cumulative.py) verifies published scores and model provenance before embedding the first sequence. The separate [verification command](cumulative_verify.py) can also check individual blocks.
