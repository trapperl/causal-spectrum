# 035–044 · Discover laws, control motion and combine predictions

Ten independent experiments continue [027–034](BATCH-RESULTS.md). The question behind all three batches is when a model should trust a law, test it, or use another predictor. The two-link studies use separate simulated systems from the single-link attachment experiments. Every run starts with fresh data. No job consumes a result from another job in this set.

| Batch | Study | What might fail? |
|---|---|---|
| [Discovery](TRIO-MATH.md) | 035 · Infer a decay rate and quadratic from noisy observations | A fitted determinant formula from [030](FAMILY.md) may outperform spectral search. |
| | 036 · Search for a polynomial law after a nonlinear change of coordinates | Good agreement on samples can hide a false equation. Check each one exactly. |
| | 037 · Look for an unseen limit of motion | A random direction or simply maximizing movement may be just as informative. |
| [Embodiment](TRIO-ARM.md) | 038 · Identify and steer a coupled two-joint arm | Compare fitted dynamics with nominal, diagonal, swapped and true parameters. |
| | 039 · Restore a plan after an external impulse | A fresh observation might provide little benefit, or replanning could hurt clean trials. |
| | 040 · Choose a probe aimed at one joint | Revisit 034's tie between directional and total sensitivity. Hold the torque budget fixed. |
| | [044 · Balance a double inverted pendulum](TRIO-BALANCE.md) | An earlier calibration may help on the original load yet fail after a change. Only the shoulder has a motor. Test undisturbed balance and recovery separately. |
| [Integration](TRIO-WORLD.md) | 041 · Use the decay rule to check a memory | Compare with the same measurements scored directly. |
| | 042 · Choose between fitted physics and a JEPA correction | A simple correction fitted to sensor readings could perform as well. |
| | 043 · Add memory to the selector | Accuracy gains may vanish with unfamiliar loads or leave actual choices unchanged. |

See the linked specifications for decision rules, metrics, data splits and limitations. The first method in each metric is the reference. Report its fraction minus each comparator's fraction. A claimed benefit requires a paired mean more than two standard errors in the favorable direction. More than two errors in the unfavorable direction is adverse. Otherwise classify the difference as inconclusive. Fractions of large errors and harm favor smaller values. Usage fractions describe behavior. These are exploratory comparisons without a multiplicity adjustment.

## Design and resources

For each study use 16 independent blocks of 128 systems, making 2,048 primary tasks per study plus matched alternatives. The block is the statistical unit, even for many predictions or plans on the same arm. The seed origin is 100,000 times the study number plus 200,000. Scored bases are the origin plus 100 times the zero-based block index. The smoke base is 200 below the origin and the timing base is 100 below it. Pilot blocks use offsets −500 and −400, with timing at −600. Development seeds 5100000 through 5499999 are excluded from scoring.

[The runner](trio_run.py) inherits the pinned checkout, time and memory limits, GPU lock, CPU fixture and atomic publishing code from earlier studies. It binds each local checkpoint to the exact smoke plan, then preserves the first model and a partial summary after each completed block. A full job has 90 minutes from smoke, a 25-minute progress watchdog and a 2 GiB CUDA allocator cap. Stop on failed checks, resource limits or expiry.

Simulation and fitting use NumPy on the CPU. The RTX 4090 scores candidates using the [integer ranker](batch_experiment.py). It rounds both operands to units of 1/4096 before summing squared differences. A 625-cost fixture per system anchors the smoke digest. The smoke test compares **all** actual ranking costs as well as the fixture against the CPU path. The planning timer counts the ranking operations. The fit timer also covers simulation, decision logic and scoring outside the ranker. Use elapsed and compute time separately.

## Light verification

The [review tool](trio_verify.py) checks identity, smoke, timings, model digest, totals, rates and paired statistics for **all** blocks. Recompute paired standard errors from the 16 differences of proportions as a second check on the integer-moment calculation. Only two distinct blocks per full study need CPU replay across reviewers.

1. Claude checks block zero on the GPU host using the CPU implementation. This verifies the exported model and its discrete fields. The absolute tolerance is 0.00001 per floating-point field.
2. The independent review checks block 1 + (7 times the study number modulo 15). It must have the expected fixture digest and denominators. Both reviewers allow at most one percentage point of disagreement per score and report any differences.
3. For 036, **all 2,048 rows** are checked. Each stores three proposals with rate numerators. Recreate the rational maps from their seeds and verify the original and edited multipliers using exact interpolation and independent [coefficient expansion](trio_polynomial.py). Neither check retrains a model. The supplied vocabulary and family limit what recovery means.
4. Preserve discrepancies. If a replay fails, inspect that study before accepting its result. Keep unexpected claims provisional pending independent evidence. Prior experiment blocks are outside this run.

## Reproduction

From the repository root, with the [existing environment](../COMPUTE.md), run the new tests or a small pilot on CPU. The GPU parity test requires PyTorch and CUDA. Use a fresh output directory per study.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s binary -p 'test_trio*.py' -v
S=044
OUT=runs/pilot-$S
for stage in smoke full; do
  python binary/trio_run.py --study "$S" --profile pilot --stage "$stage" --out "$OUT" || exit 1
done
python binary/trio_verify.py --out "$OUT"
~~~

The [shared scoring code](trio_experiment.py) prints the [reference fixtures](trio-results/cpu.json) when run directly. For independent review of a returned result use the exact code revision in its request and run the following command on that checkout with its screened outputs available.

~~~sh
python binary/trio_verify.py --out results/044-double-pendulum --peer --commit "$CODE"
~~~
