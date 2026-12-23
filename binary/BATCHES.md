# 027–034 · Two batches, one review

Can the learner discover a rule for combining earlier discoveries? Can it distinguish an invariant from a coincidence? Which parts improve a controller when the load on a joint changes? All eight studies have separate seeds, summaries, failure handling and checks. None needs another study's results to start.

## Where the project's mathematics enters

This is a targeted review of the [research index](../RESEARCH_INDEX.md), the [predictive memory notes](../docs/quantum.md), the [contextual equivalence argument](../docs/context.md), the [JEPA controls](../jepa/SEPARATION.md) and the recent motion experiments. Each reuse has a test against a simpler alternative.

| Project result | Use in this batch | Check that could disprove the benefit |
|---|---|---|
| [021 structure selection](INQUIRY-RESULTS.md), [024 compression](SCIENTIST.md), [025 pairs](CUMULATIVE-RESULTS.md) | 027 searches over sparse couplings of two compressed response functions. | Fixed addition, one extra term and a dense fit use the same data. Additive twins reveal overfitting. |
| [Centered spectral representations](../docs/context.md) | 029 looks for directions in lifted coordinates that change least under the dynamics. This is a different eigenproblem from the original context graph. | A constant is excluded. Damped twins and fresh long trajectories expose false conservation. |
| [Exact equivalence](../docs/context.md) | 030 separates discovery from verification. Every coefficient of an explicit polynomial difference must vanish. | Tiny changes to either the motion or the conjecture should invalidate a proof even when sampled tests pass. |
| [012 fitted motion](GLIDE.md), [021 structured features](INQUIRY.md) | 028 estimates inertia, restoring force and drag from noisy integrals and plans 625 possible torque paths. | Compare nominal motion, omitted drag, mismatched learned dynamics and true parameters. |
| [Spectral alignment](../jepa/model.py), [023 frozen readouts](INQUIRY-RESULTS.md) | 031 tests the original JEPA with spectral alignment, a physics feature or a learned correction to the physics prediction. | Compare matched initialization, swapped features, no neural encoder and direct physics on ordinary and extreme payloads. |
| [026 selective retrieval](ARCHIVE-RESULTS.md), [003 independent evidence](NIGHT.md) | 032 compares recall with fresh estimation. 033 spends additional observations on uncertain cases. | Test stale recalls, equal-budget random probes, repeats, always and never. |
| [R102, R136, R178 and R185](../docs/quantum.md) | 034 uses two indistinguishable rest states, common continuations, a squared-error lower bound and direction-dependent probe choice. | Compare blind memory, the mean forecast, a random intervention and maximizing average sensitivity or total motion. |

R102 motivates the use of a later action to expose hidden information. R136 suggests checking whether a set of measurements is closed under future actions. Here rest observations alone fail that test because different loads yield the same initial reading and different continuations. The midpoint identity in R178 applies directly to the paired Euclidean forecasts. R185 supplies a comparison of quadratic forms. The finite differences in 034 are an experimental analogue. No quantum device, universal closure result for nonlinear mechanics or general complexity result is claimed.

## Math and embodiment

* [027, 029 and 030](BATCH-MATH.md) cover composition, invariants and exact certificates.
* [028, 032 and 033](BATCH-ARM.md) cover a simulated single-joint arm, remembered dynamics and probe cost.
* The two remaining embodiment experiments are described below. All data are simulated. Quantities from different studies have different denominators.

### 031 · Can a physical prediction help a million-parameter JEPA?

Train the repository's [JEPA](../jepa/model.py) twice from the same random initialization in every block. Both see the same 256 training arms, 24 batches of 64 and the same moving-average targets. Four observed angle and angular-rate pairs at ticks 8, 16, 24 and 32 become four 16×16 sensor maps. Four fixed torque trajectories start at rest. The training future for each is a noisy terminal angle and rate represented the same way. The plain model predicts future representations. Its spectral twin also receives the existing alignment penalty of weight 0.25. For each intervention split observed angles at the minibatch median and retain the positive nonconstant modes of the response kernel. No future labels of test arms enter the encoder, thresholds or fitting.

After freezing the hosts, fit one ridge head per branch to noisy training angles. All learned heads have the 32 noisy angle-rate samples. The neural heads also have 64 JEPA prediction features. **Attached** appends the fitted physical prediction to the spectral head. **Wrong** permutes that prediction by one arm within the split. **Residual** trains the spectral head to predict the error in the physical forecast and adds the forecast back. **Nonneural** adds physics to a linear readout of the sensor history. **Physics** directly integrates the learned law. Hyperparameters are fixed in [batch_host.py](batch_host.py). The export records the seed, training recipe and fitted feature gains. Rebuild both hosts and heads with `batch_host.rebuild(base)` from the reviewed code.

Training masses range from 0.30 to 1.00 kg. Half the test arms use this range and the rest use 0.05–0.22 or 1.08–1.25 kg. Check final angle within 0.025 and 0.005 radians. Choose among the four branches for a random angle target of 0.17–1.05 radians. Score exact best choice and regret at most 0.01 radian. This is a branch-choice test, with no final velocity objective. An early development check found saturation on ordinary loads, motivating the extrapolation and residual tests.

Require an extreme-load accuracy gain for residual over spectral, attached and wrong. **Separately** require a gain over direct physics and nonneural to claim a neural advantage. Compare attached to spectral and wrong, and spectral to plain on the same metric. Report ordinary, tight and choice scores even at a ceiling.

### 034 · Which push distinguishes two possible mechanisms?

Each test has four calibrated memories, arranged as a pair of payloads and a pair of drag values. Calibration uses noisy 32-step trials. The learner knows which pair is relevant. The hidden member is randomized. At rest the two alternatives look identical. No family or sign can be recovered from rest alone. A test is a single 36-tick pulse train from 32 equal-duration and equal-squared-torque candidates. Measure final angle and speed with standard deviations 0.014 radian and 0.12 rad/s.

For each pulse train, whiten the two predicted endpoint differences by those sensor scales and form the two-column matrix D. **Direction** maximizes the relevant diagonal of the Gram matrix DᵀD. **Average** maximizes its trace. **Motion** maximizes squared movement of the mean predicted endpoint. **Uniform** draws a pulse train independently. Every policy sees the same noise realization and selects the nearer of its two memories. A reversal of rankings between the two axes witnesses an indefinite difference of Gram matrices.

Evaluate 32 unseen command sequences per pair from rest. Blind chooses the first memory without observing the probe. Midpoint averages the two fitted predictions. For true endpoints a,b, any common prediction m has balanced error

$$
\frac{(m-a)^2+(m-b)^2}{2}=\left(m-\frac{a+b}{2}\right)^2+\frac{(a-b)^2}{4}.
$$

This is a lower bound for the no-probe setting only. Require directional identification above uniform and blind, and forecast accuracy within 0.025 radian above midpoint. Test superiority to average and motion separately. Report the frequency of ranking reversals, payload and drag accuracy, large misses over 0.10 radian and the midpoint identity check. The known pair simplifies the inference task. [Implementation](batch_direction.py)

## Common protocol

Every study uses 16 independent blocks of 128 tasks. The statistical unit is the block. Require the paired mean improvement above twice its standard error for a positive claim. Below minus two errors is adverse. Otherwise report an inconclusive comparison. No multiplicity correction. Register outcomes separately without selecting seed, checkpoint or task after looking at scores.

Set B = 100000 × (study number + 2). Final bases are B + 100j for j from 0 through 15. Reserve B−100 for timing, B−200 for smoke, B−600 for pilot timing and B−500 and B−400 for the two pilot blocks. Development uses bases below 2890000. The shared runner saves block zero regardless of performance, checkpoints after each block and enforces the 90-minute wall limit.

[Ranking](batch_experiment.py) rounds both predictions and targets to 1/4096, ties to even, before CUDA int64 squared-error sums. Exact CPU parity is mandatory in smoke. The 625-cost independent fixture per task supplies the stable digest. Other costs are real model selections or control decisions. The planning timer covers candidate ranking, the fit timer includes simulation, inference and scoring, and other includes the fixture. Do not read the fit timer as training time alone.

Run a CPU pilot from the repository root with a new output path per study. Full runs use the pinned requests, one at a time. The verifier checks all paired statistics, score totals and fixture digests before comparing selected blocks. Allow at most one percentage point per score per block and 1e-5 per exported float. Discrete fields must match. The GPU test requires CUDA.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s binary -p 'test_batch*.py' -v
for S in 027 028 029 030 031 032 033 034; do
  OUT=runs/pilot-$S
  for stage in smoke full; do
    python binary/batch_run.py --study "$S" --profile pilot --stage "$stage" --out "$OUT" || exit 1
  done
  python binary/batch_verify.py --summary "$OUT/summary.json" --all || exit 1
done
~~~
