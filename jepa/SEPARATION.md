# Teaching a JEPA to distinguish two possible futures

**The new loss improved hard-case accuracy with all three encoders.** With spectral pretraining, it raised accuracy from 78.25% to 88.23% when both predictors trained on identical examples. A simpler version using ordinary observations reached 86.06%. The advantage came with a tradeoff. The prediction was less similar to the correct future, but its similarity to the incorrect future fell further.

[Protocol](SEPARATION_PROTOCOL.md) · [All 90 runs](results/separation.json) · [Validation follow-up](results/separation-validation.json) · [Reproduce](#reproduce)

## Main test at 320 updates

We used the [selector task](CURRICULUM.md). A bright selector lamp tells a display to copy the first candidate lamp. A dim selector chooses the second. If the candidates disagree, always copying the first scores 50%. These decisions are the main test. Scores below average the same five seeds and 128 new layouts. We fixed the final checkpoint before training.

| Four-switch pretraining | Original JEPA | JEPA on paired examples | Paired examples with separation | Gain from loss alone | SD of paired gains |
|---|---:|---:|---:|---:|---:|
| Baseline | 50.91% | 51.08% | 54.61% | +3.54 pts | 0.76 |
| Exact grouping | 75.77% | 76.19% | 86.83% | +10.64 pts | 0.28 |
| Spectral grouping | 78.60% | 78.25% | **88.23%** | **+9.99 pts** | 0.87 |

The gain column subtracts paired JEPA from paired separation using unrounded scores. Both see the same 128 histories per update. The original run uses 64. For each original example we invert the two candidate flashes while keeping the selector, scene, timing and query fixed. That yields the opposite future for the same display. Each paired example contributes in both directions.

The original weights at steps 160 and 320 matched the previous easy-first run exactly for each seed and encoder. The scores differ slightly because this experiment uses a fresh panel.

### Did the improvement depend on the math?

All five seeds improved under all three encoders. With separation, spectral pretraining beat baseline by 33.62 points and exact grouping by 1.40 points. The loss itself helped exact grouping slightly more than spectral grouping. Most of the gain over baseline was shared by the two grouping approaches.

| Seed | Paired spectral JEPA | Spectral with separation | Difference |
|---|---:|---:|---:|
| 11 | 82.19% | 92.05% | +9.85 |
| 22 | 74.33% | 84.91% | +10.58 |
| 33 | 75.38% | 86.39% | +11.01 |
| 44 | 77.13% | 86.89% | +9.76 |
| 55 | 82.20% | 90.94% | +8.74 |

Following the [R185 note on directional sensitivity](../docs/quantum.md#r185), we also checked each held-out query separately. The mean improvement across seeds was positive on all 24 queries with the spectral encoder, ranging from 8.07 to 11.62 points. This is a descriptive check on interventions, with no quantum computation involved.

## What changed in training?

The project uses squared distance between normalized embeddings. Let $p$ be the prediction, $y$ the observed teacher embedding and $n$ the other possible future. The signed gap is $g=p^\top(y-n)$. We add a smooth penalty that is largest when the wrong future is preferred.

$$
L=\lVert p-y\rVert_2^2+2\tau\log(1+\exp(-g/\tau)),\qquad \tau=0.1.
$$

We fix the weight and temperature for every run. The teacher and the two target embeddings are held fixed when taking gradients. Only the trainer receives targets. The predictor sees the history and ordered actions. See the [loss implementation](separation.py), [training loop](separation_train.py) and [derivative tests](test_separation.py).

The earlier model drifted toward both futures. On the new hard cases, separation widened the gap between them even after 320 updates.

| Spectral model at 320 | Paired JEPA | Separation |
|---|---:|---:|
| Mean cosine to correct future | 0.6451 | 0.5924 |
| Mean cosine to wrong future | 0.4825 | 0.3553 |
| Mean signed gap | 0.1626 | 0.2371 |
| Both answers correct when only the selector flips | 57.21% | 76.64% |
| Correct brightness via a supervised training-only readout | 93.83% | 97.80% |
| Disagreement accuracy with quarter-strength flashes | 55.20% | 58.23% |
| Accuracy on all examples, including agreements | 84.71% | 91.91% |

The gain concerns choosing the correct outcome. There is no evidence here of improved fidelity to every feature of the scene. Weak flashes remain a limitation. When we hid the selector on disagreement cases or removed all flashes on the full panel, all 90 final models scored 50%.

## Which mathematical tool helped?

We tested three additional ways of choosing the direction in the penalty. In each case the squared error still uses the full target. These comparisons are exploratory.

| Direction at step 320 | Histories per update | Baseline | Exact | Spectral |
|---|---:|---:|---:|---:|
| Difference between matched futures | 128 | 54.61% | 86.83% | **88.23%** |
| Response groups within the ordinary batch | 64 | 52.64% | 84.40% | **86.06%** |
| Leading eigenvector projection | 128 | 53.12% | 81.37% | 82.79% |
| Mean signed difference by display | 128 | 54.13% | 84.12% | 85.37% |

**Response groups are the practical option to try next.** Inspired by the [contextual equivalence argument](../docs/context.md), group observations of the same query by visible response. Subtract the average teacher embedding for dim outcomes from the average for bright outcomes. Orient this vector toward each training example's observed response. This estimates a direction from the original batch alone. It gained 7.46 points over the original spectral run using the same 64 histories. It requires a hand-designed brightness readout and observations of both outcomes within the batch. The joint runner caches all methods together, so this comparison measures data requirements rather than wall-clock savings.

**One eigenvector lost useful information here.** For each display, estimate the leading unit eigenvector $v$ of the training second moment of matched differences $d=y-n$. Replace $d$ with $vv^\top d$. The leading direction captured 29.45% of the squared difference energy on average over 20 display and seed combinations. It underperformed the signed mean by 2.58 points with spectral pretraining. Both estimates used only the training stream. The earlier spectral encoder keeps several response directions. The one-direction restriction here is a separate experiment.

## Would validation have caught the drop?

At step 160 the main panel gave 96.60% for spectral separation and 88.82% for paired spectral JEPA. At 320 the scores were 88.23% and 78.25%. The new loss improved both comparisons, but did not prevent the decline.

After seeing that pattern we added a [stopping check](separation_validation.py). For each run, choose between checkpoints 160 and 320 by disagreement accuracy on 64 fresh layouts and 24 familiar queries. Break ties toward 160. Then score only the selected checkpoint on another 128 new layouts and the 24 held-out queries.

| Selected by validation | Baseline | Exact | Spectral |
|---|---:|---:|---:|
| Original JEPA | 50.92% | 76.24% | 89.61% |
| Paired JEPA | 51.20% | 76.78% | 88.87% |
| Paired separation | 54.72% | 90.05% | **96.60%** |
| Ordinary response groups | 52.86% | 86.94% | **94.80%** |

All five spectral separation runs and all five paired spectral controls selected step 160. The improvement was 7.73 points on the follow-up panel. This was an exploratory two-checkpoint choice. The 320-update comparison remains primary.

## Scope and next test

The 1,009,088-parameter predictor uses a frozen 975,808-parameter [four-switch encoder](README.md) and 33,280 trainable action parameters. Each seed shares one frozen baseline teacher, head initialization and optimizer settings. The grouping methods differ during encoder pretraining. The selector head already has a mechanism suited to conditional choice. The model sees all input triples with some displays during training. Only the held-out combinations of triple and display and the joint layouts are new.

There are 24,576 disagreement decisions per model on a panel. They share layouts, flash patterns and reversed candidate orders. Five paired training seeds describe variation within this simulated task. They cannot establish performance on natural video or other architectures.

The next test should learn response groups from ordinary observations without the brightness rule. Compare that approach with the hand-defined groups and matched future pairs. Keep a separate validation panel, measure faint cues and track both correct-future similarity and choice accuracy. Those two metrics can move in different directions.

## Reproduce

Use Python 3.12 from the project root. This is CPU code. All scenes are generated locally.

~~~sh
python -m pip install numpy==2.3.5
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python -m unittest discover -s jepa -t . -v
python -m jepa.train --workers 3
python -m jepa.separation_train --workers 3
python -m jepa.separation_evaluate --workers 3
python -m jepa.separation_validation --workers 3
~~~

Skip the first training command if the 15 earlier step-320 models are under `runs/switches/`. The standalone package also contains all 180 predictor checkpoints under `runs/separation/`, so both training commands can be skipped. [Evaluation](separation_evaluate.py) writes `separation.json` and the follow-up writes `validation.json` under `runs/separation/`. Floating-point results may vary slightly by platform.
