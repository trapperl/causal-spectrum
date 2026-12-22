# Does teaching the easy cases first help?

**Easy-first training helped most at the halfway checkpoint.** With the spectral encoder, accuracy on cases that required a choice was 89.12% after 160 updates, compared with 84.26% for the same examples shuffled. After another 160 identical updates the difference shrank to 77.63% versus 77.37%. Both groups lost accuracy.

The clearest result across schedules was the value of the earlier grouping task. With easy-first training, the final spectral model scored 26.72 percentage points above the baseline and 2.94 above exact grouping on the hard cases. These are differences between [four-switch encoders](README.md) reused in a particular synthetic task.

[Protocol](CURRICULUM_PROTOCOL.md) · [All results](results/curriculum.json) · [Fresh-layout diagnostic](results/curriculum-diagnostic.json) · [Reproduction instructions](#reproduce)

## The task

Four lamps flash and go neutral. A query names a selector, two candidates and an output display. A bright selector tells the display to copy the first candidate. A dim selector tells it to copy the second.

Suppose the first candidate flashed bright and the second flashed dim. Changing only the selector must reverse the prediction. If the candidates agree, the selector is irrelevant. A strategy that always copies the first candidate scores 75% overall but only 50% when the candidates differ. Those **disagreement cases** are the main test.

We held out 24 of 96 queries, excluding both candidate orders for each reserved input and display combination. All input triples also occur with other displays during training. Each test uses 128 new layouts × 16 sign patterns × 24 queries. Half the 49,152 decisions require resolving a disagreement. Decisions share scenes and queries. We compare the five paired training seeds, keeping the test scenes fixed.

## Four ways to order the same amount of training

All runs use 320 updates, each with 64 histories and four queries. Each schedule ends with the exact same 160 balanced batches for its seed. The first three schedules also share the same initial 160 batches in different orders. Each batch in the direct schedule contains both kinds of example.

| First 160 updates | Baseline at 160 | Exact at 160 | Spectral at 160 | Baseline at 320 | Exact at 320 | Spectral at 320 |
|---|---:|---:|---:|---:|---:|---:|
| Easy first | 50.57% | 72.14% | **89.12%** | 50.91% | 74.69% | **77.63%** |
| Hard first | 50.51% | 60.97% | 75.06% | 50.84% | 72.56% | 76.57% |
| Shuffled | 50.56% | 66.42% | 84.26% | 50.83% | 73.80% | 77.37% |
| Direct, balanced within batches | 50.54% | 68.03% | 84.18% | 50.89% | 74.33% | 77.37% |

All cells are mean disagreement accuracy. The easy-first schedule spends 80 updates on agreements followed by 80 on disagreements. Hard-first reverses those blocks. The step-160 comparison therefore includes any effect of having just practiced hard cases. Step 320 was the primary checkpoint to see how much persisted.

### Paired differences with the spectral encoder

| Seed | Easy first at 160 | Shuffled at 160 | Difference | Easy first at 320 | Shuffled at 320 | Difference |
|---|---:|---:|---:|---:|---:|---:|
| 11 | 90.62% | 83.92% | +6.70 | 81.02% | 81.02% | 0.00 |
| 22 | 85.42% | 80.69% | +4.73 | 73.89% | 74.03% | −0.15 |
| 33 | 88.07% | 83.41% | +4.66 | 74.22% | 73.99% | +0.23 |
| 44 | 89.34% | 84.07% | +5.26 | 77.91% | 76.97% | +0.94 |
| 55 | 92.16% | 89.23% | +2.93 | 81.10% | 80.83% | +0.26 |

Differences use unrounded values in percentage points. The halfway mean difference was +4.86 points with sample standard deviation 1.35. The final difference was +0.26 with standard deviation 0.42. Three seeds improved at the final checkpoint, one tied and one declined. There is little evidence for a durable advantage from ordering alone.

### Did the model respond when the selector flipped?

| Easy-first model at 320 | Agreement | Disagreement | Overall | Both flips correct | Disagreement with faint cues |
|---|---:|---:|---:|---:|---:|
| Baseline | 68.09% | 50.91% | 59.50% | 12.75% | 50.12% |
| Exact | 88.84% | 74.69% | 81.77% | 50.56% | 53.54% |
| Spectral | 90.84% | 77.63% | 84.24% | 56.05% | 54.99% |

The stricter paired check counts a success only if both predictions are correct when the selector alone changes. It uses 12,288 pairs of disagreement cases. Ties fail this check and receive half credit for ordinary accuracy. Removing the selector gave 50% disagreement accuracy in all 60 final models. Hiding all cues gave 50% overall. Reducing the historical flashes to one-quarter strength also erased much of the advantage.

## Why did accuracy fall as training continued?

We examined 128 more layouts after seeing the drop. For the easy-first spectral model on disagreement cases, both candidate futures became more similar to the prediction. Similarity to the wrong answer rose more. A smaller average gap made the candidates harder to distinguish.

| Exploratory measurement | Step 160 | Step 320 |
|---|---:|---:|
| Cosine similarity to correct future | 0.3695 | 0.6165 |
| Cosine similarity to incorrect future | 0.1162 | 0.4574 |
| Difference | 0.2533 | 0.1591 |
| Nearest future accuracy | 89.03% | 77.74% |
| Brightness from a supervised linear readout | 97.07% | 92.96% |

The training loss rewards similarity to the observed future. It places no direct penalty on similarity to the alternative. A [separate diagnostic](curriculum_diagnostic.py) fits a linear brightness readout to teacher embeddings from training layouts only and applies it to the predictions. It also sees a decline, although a smaller one. These checks describe the behavior of the scores. They cannot identify what caused the drift.

A useful next experiment would compare the existing objective with an extra term that rewards correct separation between the two possible futures. That version would receive both futures during training, so the comparison should include a control with the same observations. Choose stopping points on separate validation data.

## What was trained

The [earlier transfer result](RELAY.md) motivated keeping the encoder fixed. We reused 15 pretrained encoders across four schedules, giving 60 runs. Each prediction network has 1,009,088 parameters. The encoder's 975,808 parameters stay frozen and only the 33,280 action parameters update. Each seed uses a common frozen baseline teacher for all runs. The grouping loss was used in the earlier pretraining stage only. No comparison here measures the effect of skipping that stage.

The [predictor](curriculum.py) learns a 64-dimensional read for each lamp. If the reads are selector $s$ and candidates $a,b$, the display head receives

$$h = \tfrac{1}{2} \left(a+b+8s\odot(a-b)\right).$$

The design supplies the structure of conditional selection. The network learns how to read the flashes and predict a future embedding from the result. Hidden signs and candidate futures are unavailable to the predictor. The [trainer](curriculum_train.py) checks matching input batches, final sequences and initial weights. The [evaluator](curriculum_evaluate.py) verifies encoder and checkpoint hashes before scoring against two same-scene teacher embeddings.

## Reproduce

Run from the repository root with Python 3.12. NumPy performs the computation on CPU. No GPU or external dataset is required.

~~~sh
python -m pip install numpy==2.3.5
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python -m unittest discover -s jepa -t . -v
python -m jepa.train --workers 3
python -m jepa.curriculum_train --workers 3
python -m jepa.curriculum_evaluate --workers 3
python -m jepa.curriculum_diagnostic --workers 3
~~~

Skip the first training command if the 15 four-switch checkpoints at step 320 are already under `runs/switches/`. With the standalone archive, skip both training commands to evaluate the bundled weights. The evaluation writes `runs/curriculum/curriculum.json` and the diagnostic writes `runs/curriculum/diagnostic.json`. Original results are under `jepa/results/`. Floating-point results may differ slightly across systems. The [tests](test_curriculum.py) check the split, displayed outcomes, example order, gradients, scoring, shortcuts and hidden-cue controls.
