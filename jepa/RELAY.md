# Can a JEPA combine two past cues?

In the [four-switch experiment](README.md), all three models learned to predict what one switch would do. Here a display lights up only after three actions. The model must remember one flash, compare it with a second and predict the result on a selected display.

**The useful result came from transfer.** Training from scratch stayed at chance. Reusing the earlier encoders with a predictor that can multiply learned signals gave 50.13% for baseline, 82.12% for exact grouping and 84.85% for spectral grouping. [Skip to the transfer comparison](#can-a-new-predictor-use-those-features).

## Learning the relay from scratch

**All six configurations stayed near chance.** The main comparison was the recurrent predictor at update 320. Spectral grouping scored 49.89% against 49.99% for the baseline. The paired difference was −0.09 percentage points with a sample standard deviation of 0.16 points across five seeds. Even familiar action sequences on new layouts were near 50%.

| Predictor | Training | Held out at 80 | Held out at 320 | Familiar at 320 | Without candidates at 320 |
|---|---|---:|---:|---:|---:|
| Recurrent | Baseline | 49.99% | 49.99% | 50.04% | 49.98% |
| Recurrent | Exact | 49.99% | 49.90% | 49.96% | 50.02% |
| Recurrent | Spectral | 49.95% | 49.89% | 49.93% | 49.98% |
| Gated | Baseline | 49.90% | 49.92% | 49.95% | 49.94% |
| Gated | Exact | 49.87% | 50.00% | 49.97% | 50.02% |
| Gated | Spectral | 49.89% | 50.01% | 49.99% | 49.90% |

Each cell averages seeds 11, 22, 33, 44 and 55. Within each seed the six runs shared initial weights and input streams, checked by hash. Each model had 1,009,088 trainable parameters and a separate moving-average teacher. All trained for 320 Adam updates on CPU with 64 histories and six future observations per history. See the [protocol](RELAY_PROTOCOL.md) and [30 runs with paired differences](results/relay.json).

### What the score measures

Four lamps flash bright or dim during the first three frames. The fourth frame is neutral. Given this history and actions `i, j, k`, the model predicts the final image embedding. The first two actions have no visible effect. Display `k` lights up bright if lamps `i` and `j` agreed and dim otherwise.

- **Recurrent** applies the original action heads three times. **Gated** reads the initial embedding once for each input lamp, multiplies the two learned vectors elementwise and applies a display-specific projection. The latter builds in symmetry between the first two actions.
- **Held out** uses one reserved display per input pair, excluding both orders from training. **Familiar** uses the other display distinct from both inputs. Every pair occurs in training. This measures reuse of a known comparison with another display on new layouts.
- **Choice accuracy** asks which of two same-scene teacher embeddings is closer to the prediction by cosine similarity. The predictor sees neither candidate. Ties count half. **Without candidates** uses a linear readout fitted only to training teacher embeddings. Each condition has 128 layouts × 16 cue combinations × 12 action sequences. These 24,576 decisions share scenes and include reversed pairs.
- Removing the first queried cue or all cues gave 50% for every model. A [hand-coded observer](test_relay_evaluate.py) recovered 100% on small test panels with visible cues and 50% after either ablation.

### Where the math enters

The baseline learns solely from prediction error. Both grouping methods add an alignment loss derived from observed changes in the six final images, using the same weight of 0.25. They receive extra structure from a hand-designed brightness readout during training. The predictor receives no response labels.

The six comparisons of four signs are unchanged if every sign flips. This leaves eight distinct response patterns. After centering on a balanced batch, exact grouping has rank seven. The [spectral construction](../docs/context.md) spans the six pair products and omits the product of all four signs. The [geometry test](test_relay.py) verifies this distinction. The spectral target includes every comparison needed here, but neither training loss made the from-scratch predictor use them reliably.

## What carried over from the easier world?

We added two exploratory tests after the initial relay runs. Each has its own 128 fresh layouts, disjoint from the original train, validation and test layouts and from the other follow-up. We kept the same lamp positions within quadrants, visual language and comparison rule.

### Can a small classifier read the comparison?

We froze each encoder and fit supervised ridge regressions on the 192 training layouts. The first readout decodes each lamp separately from all 64 features. The second column compares the decoded signs with a hand-written rule. The last two readouts learn the six pair answers directly from the leading 16 standardized principal components, with or without their 136 unique products. The basis, scales and weights are fitted on training data only.

| Frozen encoder | One lamp | Decode then compare | Linear pair readout | Quadratic pair readout |
|---|---:|---:|---:|---:|
| Untrained | 73.53% | 61.06% | 50.40% | 52.82% |
| Four switches, baseline | 99.51% | 99.02% | 50.70% | 56.81% |
| Four switches, exact | 100.00% | 100.00% | 50.92% | 99.94% |
| Four switches, spectral | 100.00% | 100.00% | 49.89% | 100.00% |

The baseline retained the cues. Grouping made their interaction much easier to recover with this particular small readout. The six encoders trained directly on the relay scored 50.01–50.20% with the quadratic readout. These tests use labels and skip display selection. They measure accessibility of information under specific readout and dimension choices. See the [diagnostic code](relay_probe.py) and [per-seed results](results/relay-probes.json).

### Can a new predictor use those features?

**Yes, with the gated predictor.** We froze each four-switch encoder at step 320, discarded its original prediction heads and trained fresh ones on the relay. Within each seed all six predictors had identical initial weights, histories, actions and targets. All used the same frozen teacher from the baseline four-switch model for that seed. We trained just the 33,280 head parameters for 320 updates against observed future embeddings, with no auxiliary loss or classifier labels.

| Predictor | Four-switch training | Held out | Familiar | Without candidates | Quarter-strength cues |
|---|---|---:|---:|---:|---:|
| Recurrent | Baseline | 50.03% | 49.96% | 50.13% | 49.99% |
| Recurrent | Exact | 50.05% | 49.97% | 50.02% | 49.99% |
| Recurrent | Spectral | 49.99% | 50.11% | 49.97% | 49.99% |
| Gated | Baseline | 50.13% | 50.21% | 49.94% | 49.97% |
| Gated | Exact | 82.12% | 82.52% | 95.64% | 54.52% |
| Gated | Spectral | **84.85%** | **85.13%** | **97.59%** | **56.61%** |

The held-out gated results for each initialization are below. Differences use unrounded scores.

| Seed | Baseline | Exact | Spectral | Spectral − baseline | Spectral − exact |
|---|---:|---:|---:|---:|---:|
| 11 | 49.98% | 85.38% | 89.05% | +39.07 pts | +3.68 pts |
| 22 | 50.04% | 79.15% | 80.79% | +30.75 pts | +1.64 pts |
| 33 | 50.41% | 78.38% | 80.70% | +30.29 pts | +2.32 pts |
| 44 | 50.12% | 81.78% | 85.03% | +34.90 pts | +3.25 pts |
| 55 | 50.08% | 85.92% | 88.70% | +38.61 pts | +2.78 pts |
| Mean | 50.13% | 82.12% | 84.85% | +34.73 pts | +2.73 pts |

The sample standard deviations of the two paired differences were 4.17 and 0.79 points. Removing the first required cue or all cues returned every model to 50%. Weak cues sharply reduced performance. The separate calibrated readout uses labeled teacher examples from training layouts to learn a direction for brightness. Its higher score suggests room to improve the similarity metric. We keep the original two-candidate choice as the headline measure.

### What to take forward

Use the grouping loss when learning the individual effects, then give the predictor a way to combine them. Most of the gain over baseline also appeared with exact grouping. The smaller spectral advantage merits a repeat on another interaction rule. Multiplication is particularly well matched to equality between two signs. A useful next test would make the first lamp choose which of two other lamps controls the display, so that swapping the first two actions changes the answer.

The transfer experiment adds an earlier training stage, freezes the encoder and teacher, and uses a new panel. Comparisons across stages cannot isolate any one of those changes. The five matched seeds measure variation in training within a single synthetic world. The outcome appears after three specified actions with no intervening observations. This leaves open whether the same approach helps with long delays, unfamiliar rules or real videos.

See the [transfer implementation](relay_transfer.py), [all transfer scores](results/relay-transfer.json) and [world and prediction heads](relay.py).

## Reproduce

Run from the repository root. These runs used Python 3.12 and NumPy 2.3.5 on CPU. Data are generated locally. Lower the worker count to reduce memory use. Results can vary slightly with the numerical libraries.

~~~sh
python -m pip install numpy==2.3.5
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python -m unittest discover -s jepa -t . -v
python -m jepa.relay_train --workers 3
python -m jepa.relay_evaluate --workers 3
~~~

This writes checkpoints and `relay.json` under `runs/relay/`. With the relay checkpoint archive, extract it under `runs/` and skip training.

To repeat the follow-ups, first generate the [four-switch models](README.md) or use their step-320 checkpoints under `runs/switches/`. The feature diagnostic also uses the relay checkpoints. Transfer itself only needs the four-switch models.

~~~sh
python -m jepa.train --workers 3
python -m jepa.relay_probe
python -m jepa.relay_transfer --workers 3
~~~

The follow-ups write `runs/relay/probes.json` and `runs/transfer/transfer.json`. To verify the transfer experiment directly, extract the transfer archive under `runs/` so that `runs/switches/11-baseline/step-320.npz` and `runs/transfer/11-gated-spectral.npz` exist. The following command reloads the frozen encoders and new heads and writes `runs/transfer/rescored.json` without training.

~~~sh
python -m jepa.relay_transfer --evaluate-only --workers 3
~~~
