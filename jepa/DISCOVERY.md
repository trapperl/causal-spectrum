# Can the model discover which outcomes belong together?

**Yes, on clean lamp images.** A spectral graph found two groups without receiving brightness labels or a requested group count. It recovered the same partition as the brightness rule and produced identical encoder and predictor weights in all five seeds. On the hard selector cases, both scored **84.69% at update 320** and **94.16% with validation-based stopping**.

The graph is a fitted step in the training pipeline. We also tested discovery inside the neural representation. An earlier hidden layer preserved much more of the grouping signal than the final embedding. The graph itself was sensitive to sensor noise.

[Protocol](DISCOVERY_PROTOCOL.md) · [All predictions and paired comparisons](results/discovery.json) · [Group audit](results/discovery-audit.json) · [Noise experiment](results/discovery-noise.json) · [Run locally](#reproduce)

## How the model learned the groups

In the [previous study](SEPARATION.md), a hand-written rule added up the change in pixel brightness and used its sign to name two response groups. That rule entered training twice. It shaped the encoder during four-switch pretraining and defined the groups for estimating the separation loss during selector training. We replaced it in both stages.

1. Take the first eight training batches. Each has 64 histories and four observed futures. Subtract the last neutral frame from each future, keeping the entire change image. Keep the output displays separate.
2. For each display, deduplicate the change images. Connect changes with positive cosine similarity. If two images have disjoint support, a third image can still connect them through overlapping changes.
3. Apply the [normalized spectral construction](../docs/context.md) to the similarity graph. With affinity matrix $A$ and degree matrix $D$, the eigenvectors of $D^{-1/2} A D^{-1/2}$ at eigenvalue one span the connected components. Their projector groups changes without depending on a particular eigenvector basis.
4. Average the normalized changes in each group. Assign subsequent changes to the most similar prototype. The component count comes from the graph. The downstream separation loss supports two groups, so the code reports a failure if the count differs.
5. Reuse those assignments in the spectral pretraining kernel and the selector loss. Neither step needs to know which group means bright. Reversing the group names preserves the two objectives.

The graph sees the observed images, the reference frame and the display identity. It uses no simulator signs, brightness sum, paired alternative futures or test examples. The assignment rule is fitted before gradient training. These experiments still supply the action structure and the choice of what to compare. [Grouping code](discovery.py) · [Pretraining](discovery_pretrain.py) · [Selector training](discovery_train.py)

## What the groups captured

In all 20 combinations of seed and display, the graph found two components among 32 distinct changes. These corresponded to 16 possible local lamp positions and two directions of change. Overlap connected different positions within a response group. Changes of opposite sign had nonpositive similarity, so no edge crossed between groups.

We used the brightness rule only in the reference models and to check group identities after fitting. The scoring code fixes one label swap per display on calibration examples and carries that mapping to unseen layouts. The audit has 8,192 responses per seed.

| Source of groups | Group count | Agreement on new layouts | Hard prediction at 320 | Hard prediction after validation |
|---|---|---:|---:|---:|
| Hand-written brightness rule | Given | Reference | 84.69% | 94.16% |
| Graph of image changes | Discovered | 100.00% | 84.69% | 94.16% |
| Earlier neural features, 896 dimensions | Fixed at two | 97.97% | 82.27% | 91.36% |
| Final neural embedding, 64 dimensions | Fixed at two | 78.67% | 63.84% | 66.28% |

For the neural variants, a baseline JEPA trained without grouping supplies the features. For each display we normalize the observed feature changes, center them and learn the leading eigenvector of the resulting second moment. We split projections at the training mean. This is an unsupervised two-group rule. We added the earlier-layer comparison after seeing the final embedding results, so that comparison is exploratory. It shows what this particular readout can access in each layer.

### Can the graph transfer to an unseen position?

The calibration examples cover all local lamp positions. The main split holds out entire layouts. In a stricter group-only check, we removed both signs of one local position from fitting, then classified those omitted examples. Accuracy was 100% over 320 fits, covering 16 positions, four displays and five seeds.

We also inverted every other image column before fitting and assigning groups. Every 2 × 2 flash then had zero net brightness change. The brightness rule tied on every example. The graph retained 100% agreement with the original groups because the transformation preserves inner products. These tests assess group discovery alone. We did not retrain a new predictor for each transformation. [Audit code](discovery_audit.py)

## Did the groups help prediction?

On the [selector task](CURRICULUM.md), one lamp determines which other lamp to copy. The hard cases are the ones where the candidates disagree. Guessing scores 50%. Every system used the same easy-first sequence, teacher, optimizer and initial heads within a seed. The predictor sees the input frames and actions only.

| Selector training with the graph encoder frozen | At 320 | After validation |
|---|---:|---:|
| Graph groups | 84.69% | 94.16% |
| Groups learned from the final embedding | 80.69% | 91.05% |
| Graph assignments shuffled within each query | 76.87% | 88.25% |
| Ordinary JEPA loss alone | 76.99% | 88.36% |

The shuffled control preserves group sizes. At the fixed checkpoint, valid group assignments gained 7.83 percentage points over shuffled ones. The model still had difficulty when flashes were faint. The validation-selected graph model scored 64.41% on disagreements with quarter-strength flashes. Hiding the selector returned all models to chance on disagreements.

| Seed | Brightness at 320 | Graph at 320 | Earlier layer at 320 | Final embedding at 320 |
|---|---:|---:|---:|---:|
| 11 | 88.57% | 88.57% | 86.19% | 80.07% |
| 22 | 81.92% | 81.92% | 79.17% | 55.20% |
| 33 | 81.52% | 81.52% | 79.70% | 56.10% |
| 44 | 83.57% | 83.57% | 78.42% | 60.03% |
| 55 | 87.88% | 87.88% | 87.88% | 67.81% |

The paired graph-minus-brightness difference was zero on every seed. Both had identical parameter hashes at the end of encoder training and at both predictor checkpoints. Validation chose update 160 in all five runs for both methods. The precision displayed in the tables is for reproducibility. Decisions on the same scene are correlated.

### Scope

We trained 15 new encoders and compared 35 predictor runs across five seeds. The original brightness-trained spectral encoders and ordinary baseline teachers were reused. The network has 1,009,088 parameters. During the second stage the encoder is frozen and only 33,280 predictor parameters update. The fixed endpoint is update 320. The separate stopping rule chooses between updates 160 and 320 on 64 fresh validation layouts using familiar queries. Evaluation uses another 128 new layouts and 24 reserved queries. There are 24,576 disagreement decisions per run. [Evaluation code](discovery_evaluate.py)

## Where the graph breaks

A separate stress test added independent Gaussian noise to the change images during both fitting and assignment. A clean flash has magnitude one on each changed pixel. We report the standard deviation per pixel. The noise test compares grouping accuracy only. The neural predictors were not retrained on this noise.

| Noise per pixel | Graphs finding two groups, out of 20 | Brightness accuracy | Two-group spectral accuracy |
|---|---:|---:|---:|
| 0 | 20 | 100.00% | 100.00% |
| 0.01 | 0 | 100.00% | 100.00% |
| 0.10 | 0 | 99.40% | 99.83% |
| 0.25 | 0 | 84.29% | 97.48% |

Every noisy graph collapsed to one connected component. Tiny positive similarities can bridge otherwise separate groups. The last column uses the same two-group spectral split as the neural variants, applied directly to noisy image changes. It handles noise well here at the cost of supplying the group count. [Noise code](discovery_noise.py)

**The next question is how to estimate the group count under noise.** Test whether groups persist across a range of edge thresholds on worlds containing different numbers of outcomes. Keep the binary spectral split as a control where two groups are correct. The current clean-image result relies on a stable reference frame, overlapping local responses and known displays. It does not establish unsupervised discovery in natural video.

## Reproduce

Run from the project root with Python 3.12 on CPU. Data are generated locally. The first command after the tests trains the earlier four-switch models used for comparison.

~~~sh
python -m pip install numpy==2.3.5
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python -m unittest discover -s jepa -t . -v
python -m jepa.train --workers 3
python -m jepa.discovery_pretrain --workers 3
python -m jepa.discovery_train --workers 3
python -m jepa.discovery_evaluate --workers 3
python -m jepa.discovery_audit --workers 3
python -m jepa.discovery_noise
~~~

The standalone archive includes the required four-switch checkpoints, learned group estimators, encoder weights and all predictor checkpoints. Skip the three training commands to rescore them. Results go to `runs/discovery/`. The published reports are under `jepa/results/`. Floating-point results can vary by platform. [Tests](test_discovery.py) include a three-component graph, arbitrary label swaps, orthogonal changes of basis and disjoint layouts.
