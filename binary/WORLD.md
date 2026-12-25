# 010 · A world model you can use on its own or with another model

[Milestone 5 · Try the shared double-pendulum and lamp controller](BRIDGE.md) · [Cross-environment transfer results](../results/spectrum/bridge/report.md)

The model answers a concrete question. Given the current lamps, the switch settings and a button, what will the lamps do next? You can feed the answer back into it, search possible actions, or use its forecasts as features for another model.

In [009](MACHINE.md) each button's effect depended only on the switches. Here it may also depend on the current lamps. The order of actions can matter. Each new world gets a new model trained from scratch. No rule identifiers, layout parameters, future observations, pretrained weights or previous study checkpoints enter the fit.

## Try the saved model

From the repository root, Python and NumPy are enough. The standalone client and model do not import the simulator or runner.

~~~sh
M=binary/world-results/model.json
python binary/world_cli.py predict "$M" --state 9 --switches 4 --button 3
python binary/world_cli.py plan "$M" --state 0 --goal 3
python binary/world_cli.py vector "$M" --state 9 --switches 4 --button 3
~~~

The example forecast is state 7 with absolute vote margins [52, 100, 12, 6]. A smaller margin means a weaker vote. These numbers are uncalibrated. The planner returns a shortest predicted route of up to two presses, first in menu order on ties. By default all 64 settings are legal. Supply `--controls '[{"switches":1,"button":0},{"switches":1,"button":1}]'` to restrict it. A predicted route can fail when executed.

### Train from observations

Each row in [observations.json](world-results/observations.json) is a single transition, for example `{"state":9,"switches":14,"button":0,"next_state":7}`. States and switches are integer masks from 0 through 15. Buttons A–D are 0 through 3. Give 1 to 256 observations per button, with equal counts. Repeated inputs count each time.

~~~sh
mkdir -p runs
python binary/world_cli.py fit binary/world-results/observations.json runs/my-world.json
cmp runs/my-world.json binary/world-results/model.json
~~~

This reproduces the [566-byte example model](world-results/model.json) from the first development world. Only the masks, signed correlation counts and settings are saved. The 4090 run independently exports its first clean model by predetermined index. It is a model of a different machine.

### Attach to an LLM or agent

Use `python binary/world_cli.py tools` to get the two JSON function definitions. The host maps its provider's tool calls to one object per line and feeds the returned JSON back to that model. A single process can answer many requests. No remote API, API key, shell execution or physical action is part of the interface.

~~~sh
printf '%s\n' '{"name":"predict","arguments":{"state":9,"switches":4,"button":3}}' \
  '{"name":"plan","arguments":{"state":0,"goal":3}}' | \
  python binary/world_cli.py tool binary/world-results/model.json
~~~

Python hosts can call `world_model.tool(model, request)` directly. The only allowed calls are predict and plan. Keep the actuator separate, check the observations and replan after surprises.

### Attach to an encoder or prediction head

For one prediction, `world_model.vector` returns four next-state bits followed by four signed toggle votes divided by k times the sample count. For a batch, `attach` appends these eight float32 values to host embeddings without modifying the originals.

~~~python
# Run with PYTHONPATH=binary from the repository root.
import numpy as np
import world_model as wm

model = wm.load("binary/world-results/model.json")
x = np.full((1, 4, 1), 9 + 16*4)  # one world, four buttons, one context
host = np.zeros((*x.shape, 32), np.float32)  # replace with encoder output
augmented = wm.attach(model, x, host)
np.testing.assert_array_equal(augmented[0, 3, 0, -8:], wm.vector(model, 9, 4, 3))
~~~

For a JEPA or other continuous model, supply a decoder for the current lamp and switch masks and train a head on the augmented embedding. The adapter is frozen. There is no gradient through the discrete fit. This is a protocol for a shared state and action space. Raw pixels, unconstrained text and arbitrary latent spaces need a separate grounding step. The [repository JEPA](../jepa/README.md) predicts a different observable with a different action meaning. No training result here measures that neural system or an actual LLM.

## Mathematical model

Pack the current lamp bits and switch bits into x = state + 16 × switches. For each button and output lamp, the observed toggle has sign z = +1 if that lamp changed and −1 otherwise. Use Walsh characters of the eight inputs, including the constant term.

$$
\chi_m(x)=(-1)^{\mathrm{popcount}(m\,\&\,x)},\qquad
w_m=\sum_{i=1}^T z_i\chi_m(x_i).
$$

Rank the 37 masks of degree at most two by absolute correlation, preferring smaller masks on ties. Keep four per button and lamp. Predict a toggle when the sum of their weighted characters is positive. A tie retains the old bit. This is a single-pass correlation fit with a top-four selection, 64 stored weights and 64 mask indices. A signed pair parity needs degree two. An inverted two-input conjunction can use four terms. The degree-three challenge deliberately breaks the default assumption.

Exact count arithmetic and deterministic ties make CPU and CUDA paths comparable. Timing includes transfers and synchronization for each fit and complete-grid inference. Simulation, planning, the downstream alarm task and scoring use the CPU.

## Ten tests and the CPU development results

Each world randomly assigns four single-bit parities, four pair parities and eight conjunctions across the sixteen button and lamp combinations, with randomized inputs and signs. These are resettable, fully observed simulations. Four entire switch configurations and every lamp state at each are withheld for rollouts and planning. For each button, independently shuffle the other 192 contexts. Reserve 128 as a training pool and 64 for one-step auditing. The default fit uses only the first 64 training contexts per button.

The [CPU pilot](world-results/pilot.json) comprises two independent blocks of 128 worlds at bases 1198100 and 1198200. Percentages score complete four-bit states, except for goal attainment and binary alarms. Use the separate [4090 request](../requests/010-world-model.md) for the fixed evaluation. Two development blocks cannot establish the size or robustness of an effect.

| Test | Comparison | Development result |
| --- | --- | --- |
| 1. Held-out prediction | Learned vs nearest observed toggle by Hamming distance vs keeping the current lamps | 97.80% · 49.25% · 6.05% |
| 2. Data required | 8, 16, 32, 64, 128 examples per button | 36.38% · 50.55% · 74.09% · 97.80% · 100% |
| 3. Interaction order | Degree 1, 2, 3 on the same worlds | 53.21% · 97.80% · 94.93% |
| 4. Label corruption | Independently flip 10% or 20% of training output bits | 82.93% · 57.26% |
| 5. Selective answers | Under 20% noise, keep the half with highest minimum absolute margin vs a random half in expectation | 73.97% · 57.26% |
| 6. Autonomous simulation | Steps 1, 2, 4, 8 on entirely new switch configurations | 88.60% · 82.91% · 76.64% · 70.70% |
| 7. Two-press goals | Model planner vs random ordered pair on eligible targets | 86.50% · 12.93% |
| 8. Rule change | Scheduled fresh fit vs frozen after one toggle rule reverses | 97.83% · 73.39% |
| 9. Missing terms | Triple parities at degree 2 vs 3 | 8.95% · 97.51% |
| 10. Second model | Alarm classifier alone, with correct forecasts, with another world's forecasts | 63.91% · 88.18% · 64.69% |

### What these comparisons measure

- In tests 1–5, budgets use nested prefixes and noise levels use the same corruption tape. Margin ranking uses no audit answers. Even high scores on novel lamp states can conceal poor transfer to new switch settings.
- Rollouts start at all 64 reserved contexts and follow a common sequence of random buttons without correcting predicted states. Giving the true previous state solely on the eighth transition yields 88.58%. This separates accumulated errors from the harder switch split.
- For planning, the simulator samples an attainable target via a uniformly chosen valid ordered pair. It excludes goals attained immediately or in one press at that setting. Neither policy sees the witness. Both execute exactly two actions with switches fixed. The model minimizes predicted terminal Hamming distance across 16 pairs, including repeats. The result table conditions on feasibility. The paired score includes every reserved start, counting ineligible starts as zero gain.
- The change test schedules a refit on the second 64 examples per button. The updated model has used 512 queries including its original fit, the frozen model 256. Also report accuracy on the changed bit and the same refit without drift. Change detection itself is tested in 009.
- The alarm is a hidden majority of three randomly selected, optionally inverted **next** lamp bits. Give a separate linear correlation classifier for each button the eight current bits and a bias. Each classifier learns from the same 256 alarm labels on the second half of the training pool, disjoint from the world model's examples. Each weight is the sum of its feature times the signed alarm label. A positive score predicts an alarm. The attached arms append the eight public features, centering next bits at ±1. One uses the right world and the other uses the preceding world's trained model at the **same inputs**. No future bits enter prediction. This tests a small host on an outcome that depends directly on the state. It gives no evidence about the performance of a particular large model.

### Decision and cost

The two main predictive and control endpoints are paired gains in `clean/learned-nearest` and `planning/learned-blind` on `correct`. Assess the attachment separately against **both** controls in `alarm/attached-host` and `alarm/attached-mismatched`. Require each gain in a claim to exceed two paired block standard errors. Report adverse differences below minus two standard errors and keep small differences inconclusive. This is a screening criterion. Report the rest as exploratory diagnostics. The independent units are freshly sampled blocks, even when several trajectories share one world.

Each block fits 13 models per world across the conditions. The default fit reads 256 transitions. With Python 3.12.16 and NumPy 2.3.5 on the development CPU, a single in-memory fit took 0.101 ms median and 1.426 ms at the 95th percentile over 101 repetitions. One prediction took 0.041 ms median. These exclude process startup, file access and data generation. The two complete development blocks took 1.29 and 0.93 seconds, including generation, all fits, inference and scoring. Peak process memory was about 83 MiB. Machine load affects these short timings. A GPU speedup is an open question.

The runner records `timing.phase_seconds.fit_64` for the total default training time and `timing.phase_seconds_per_machine.fit_64` for its amortized cost. Compare against `inference_64` for all 1,024 state-action inputs per machine. Inspect total model fits, all fit and inference times, alarm time, CPU seconds, wall time, machines per second, elapsed time including smoke and pauses, and peak memory. Amortized batch cost differs from single-call latency.

## Reproduce

Use Python, NumPy 2.3.5 and Linux for the benchmark. The following commands use CPU development and pilot seeds only. CUDA tests run when CUDA is available. The pilot output directory must be fresh.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s binary -p 'test_world*.py'
python binary/world_dev.py
python binary/world_run.py --profile pilot --stage smoke --out runs/world-pilot
python binary/world_run.py --profile pilot --stage full --out runs/world-pilot
python binary/world_verify.py --summary runs/world-pilot/summary.json --indices 0 1
~~~

The development command verifies the saved example and prints fresh timings and results. The [CPU smoke reference](world-results/cpu.json) covers four worlds at 1199800. CUDA smoke compares each mask, weight, next state and margin across all 13 fits, then checks the complete block digest including downstream scores. The full runner exports its model next to the summary, checkpoints after each block and writes local progress to `live.json`. For independent replay, keep `model.json` beside `summary.json`. Include block 0 to check the identity of the export.
