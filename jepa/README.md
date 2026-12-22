# Four switches • a one-million-parameter JEPA

**Response grouping improved accuracy early in training and when the cues were dim. All three methods tied on the main test at the end of training.** This is a controlled study of retaining a brief cue in a four-frame history.

Each of four lamps flashes bright or dim and returns to neutral. Given the history, the model predicts an embedding of what a camera would see after pressing a particular button. A separate evaluator checks whether that prediction is closer to the bright or dim future for that scene. The model sees neither candidate at prediction time.

[Comparison protocol](PROTOCOL.md) · [Raw results, curves and input hashes](results/four-switches.json) · [Context proof](../docs/context.md) · [Predictive memory](../docs/quantum.md)

![Held-out accuracy across five seeds. All methods tie at step 320 with full cues. The spectral arm leads at step 80 and under dimmed cues.](results/comparison.svg)

## Results

Each entry is the mean of five seeded runs. Every run used the same 128 held-out layouts, each with 16 possible combinations of responses and four actions, giving 8,192 decisions per condition. Chance is 50%.

| Same-scene future choice | Baseline | Exact grouping | Spectral grouping | Spectral − baseline |
|---|---:|---:|---:|---:|
| **Step 320, full cue (primary)** | **100.00%** | **100.00%** | **100.00%** | **0.00 pp** |
| Step 80, full cue | 97.60% | 98.86% | 99.79% | +2.19 pp |
| Step 320, half contrast | 99.63% | 99.96% | 99.99% | +0.36 pp |
| Step 320, quarter contrast | 90.45% | 94.56% | 97.33% | +6.88 pp |
| Step 320, cue removed | 50.00% | 50.00% | 50.00% | 0.00 pp |

The half and quarter contrast tests were added after the first seed reached ceiling on validation. They are exploratory. They dim only the historical pulse, with the same trained weights, underlying scenes and full-strength future candidates. No checkpoints were selected by performance.

### Paired results

| Seed | Step 80, full cue, spectral gain over baseline | Step 320, quarter cue, spectral gain over baseline |
|---|---:|---:|
| 11 | +2.80 pp | +7.31 pp |
| 22 | +2.10 pp | +7.28 pp |
| 33 | +2.78 pp | +7.57 pp |
| 44 | +1.42 pp | +5.99 pp |
| 55 | +1.84 pp | +6.27 pp |
| Mean ± sample SD | +2.19 ± 0.60 pp | +6.88 ± 0.70 pp |

Differences use unrounded values. Seed variation measures sensitivity to initialization and sampling on this split. The trials reuse the same layouts, and the 16 signatures for each scene share a background. These decision counts cannot be treated as independent evidence across tasks.

### A second way to score the model

Each run learns its own teacher. Relative similarity to two teacher outputs can reach 100% even if actual embeddings differ substantially. As a check, fit one linear ridge readout per action on teacher targets from training layouts only, then decode the predicted response on new layouts with no candidate futures. Each model has its own readout fitted by the same procedure.

| Step 320 | Baseline | Exact grouping | Spectral grouping |
|---|---:|---:|---:|
| Readout accuracy, full cue | 96.67% | 99.95% | 100.00% |
| Readout accuracy, quarter cue | 72.03% | 82.65% | 86.98% |
| Mean distance between opposite teacher targets | 1.129 | 1.297 | 1.436 |
| Context effective rank | 21.80 | 21.90 | 11.24 |
| Mean squared latent prediction error | 0.0922 | 0.1114 | 0.1135 |

Spectral grouping concentrated the embedding in fewer directions. Effective rank is the exponential of the entropy of the normalized covariance eigenvalues. Its reduction could sacrifice other information. The baseline had the lowest raw latent error. Each arm's target space and target separation differ, so these errors alone cannot rank physical prediction accuracy.

## What changed

Every model uses the same [encoder, EMA teacher and four action heads](model.py). The context encoder maps a flattened 4 × 16 × 16 grayscale history through an 896-unit tanh layer to a normalized 64-vector. Each head uses two 64-wide layers with an intervening tanh. The teacher encodes one future image repeated over four input slots. Algebraically this sums the four input weight blocks. It receives no gradient. There are **1,009,088 trainable parameters** plus **975,808 teacher parameters**.

- **Baseline.** Minimize mean squared distance between unit-length predictions and teacher embeddings, averaged over all histories and actions.
- **Exact grouping.** Add a loss that makes context similarities agree with grouping histories by their complete four-action response signature.
- **Spectral grouping.** Add the same kind of loss using the positive nonconstant directions of the shared-context kernel. Two histories can agree on some interventions and disagree on others. This gives partial credit for a partial match.

For the two auxiliary arms, the model receives a structured training signal. A hand-designed readout takes the sign of the brightness change in the observed future relative to the last neutral frame for each action. Training supplies all four outcomes for each history. Only the auxiliary losses convert these observations to response signs. The hidden simulator state, signs, future candidates and grouping matrices are absent from predictor inputs.

Let $Z$ contain the normalized history embeddings, $H$ center rows across the batch, and $G=HZZ^\top H$. Each auxiliary arm adds $0.25(1-\langle G,K\rangle_F/\|G\|_F)$ with a small numerical floor and unit Frobenius target $K$. Exact grouping uses the centered projector onto response classes. Spectral grouping constructs a binary table with one column per action and observed sign, applies the [normalized context rule](../docs/context.md), removes the global constant, and uses the projector onto the remaining positive modes.

**What the eigenvectors tell us here.** In each balanced batch the four columns of the sign matrix $E$ are centered and mutually orthogonal. Its Gram matrix $EE^\top$, after normalization, gives exactly the spectral target. The four independent responses span four directions. Exact grouping retains 15 directions, including combinations of the responses. The [kernel test](test_model.py) verifies both ranks and the equivalence. These results support the additive response signal in this task. They do not show that an eigensolver is necessary.

## Limits and follow-up

The [world](world.py) has independent switches. A hand-written observer can sum the signed change in each quadrant and recover every visible response perfectly, even at quarter contrast. This makes the task a cue retention check, with a straightforward shortcut. Individual lamp positions recur across splits. Whole layouts are held out. The model has a finite stack of frames and one-step action heads. It does not infer unknown causal graphs or plan action sequences.

The next test should require **interactions**. For example, make the same button brighten or dim a lamp depending on whether two past cues agree. Keep the current arms and train-only readouts, and ask whether the lower-rank representation discards the combination that matters.

## Reproduce

Run from the repository root with Python 3.12 and NumPy 2.3.5. No external data or GPU is required. The implementation uses NumPy on CPU. Checkpoints store the prediction network and EMA weights for inference and evaluation. They omit optimizer state.

~~~sh
python -m pip install numpy==2.3.5
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python -m unittest discover -s jepa -t . -v
python -m jepa.train --workers 3
python -m jepa.evaluate
~~~

For Windows PowerShell use the following commands from the same directory.

~~~powershell
python -m pip install numpy==2.3.5
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -m unittest discover -s jepa -t . -v
python -m jepa.train --workers 3
python -m jepa.evaluate
~~~

If you already have the checkpoint bundle, extract it under `runs/` so that `runs/switches/11-baseline/training.json` exists. Skip training and run the evaluation command. For a quick smoke test use a separate output directory.

~~~sh
python -m jepa.train --steps 8 --seeds 11 --out runs/smoke
python -m jepa.evaluate --out runs/smoke
~~~

The default training run writes to `runs/switches/`. Set `--workers 1` to reduce CPU use. Each of 15 runs trains for 320 updates with 64 histories and 256 action targets per update. Wall times in the recorded results include checkpoint writing and concurrent CPU workloads. Floating-point results can vary by platform. The evaluator checks the hashes of the initial weights and the complete input stream across arms within each seed. It writes `results.json` in the chosen output folder. The published [JSON](results/four-switches.json) includes the entire recorded evaluation, validation results, learning curves and timing. To regenerate the bundled chart run `python -m jepa.plot`.
