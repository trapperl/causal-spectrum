# 136 · Can a model learn when to change decoders?

In [135](../135-exceptions/report.md), reverting to 134 across a whole board when exceptions clustered avoided the compact-patch regression. From the paired counts in [135's score](../135-exceptions/summary.json), that fallback won 3,514 scattered worlds, tied 80 and lost 502 against 134. Can a small model predict when switching to 134 will save errors? Use fresh training and test worlds. Do not train on the historical 502 or try to identify those particular worlds.

## Primary experiment

Hold the observations fixed. After four calibration boards, [134](../../binary/adapt134.py) chooses one command and a universally readable board with 144 fresh signs. All strategies in the primary comparison see the exact same observations. Keep the fitted [130 table](../130-forest/model.u16), readout, placement optimizer and 110 forecast graph unchanged.

* **Original** uses 134's completion. Unanimous evidence from at least 16 paired sites gives a strong global relationship between signs. A contradiction turns off that assumption.
* **Count** uses [135's minority rate](../../binary/except135.py) in eligible cases. There must be at least 16 sites measured under both commands and a nonzero minority of at most one eighth. Preserve measured signs. Else use original.
* **Fallback** uses count unless 135 detects a cluster. In that case use original everywhere. This was 135's secondary strategy. It is the incumbent in 136.
* **Selector** chooses between fallback and original before seeing the scored start or future commands. Stay with fallback if maps agree or the predicted reduction is zero or negative. Output one whole map.

This adapts [123's paired training idea](../123-outcomes/math.md) to completed maps. The target is the number of 16-step cell errors under fallback minus errors under original on the same training future. Train only on worlds where the predicted maps differ. Retain all ties in forecast error on these worlds. The sign chooses a strategy, and the magnitude lets a costly mistake matter more. The private simulator provides these labels only during training. No strategy has access to the generator family, true exception count, unobserved directions or private future at inference.

## Evidence and learning

The [features](../../binary/decide136.py) combine three kinds of information.

1. Count observed agreements, minority sites and neighboring pairs, using the exact graph statistics from 135. Include uncertainty and roughness of the visible signs after four and five boards.
2. Temporarily hide one sign at every paired site in two checkerboard folds, keeping its other sign. Compare 134 and count on the hidden public signs. The [two-fold calculation](../../binary/holdout136.py) uses neither an extra physical observation nor any private truth. These are predictive features from adaptively collected data. They are not independent validation.
3. Measure where the maps disagree, including the number of disagreements near exceptions. Estimate consequences by simulating the same 32 independent proxy futures on each candidate with [133's pivotal-step calculation](../133-influence/protocol.md). Include counts of uses, pivotal uses and time left after first divergence. The simulated starts and commands are independent of the scored future.

The [integer learner](../../binary/trees136.py) starts at the training mean and fits 32 successive regression trees of depth at most three to residuals. Each feature has up to 15 candidate cuts from its training ranks. Keep at least 48 rows per child. For a node of size n and total residual R, a left child of size k and sum L receives split score (nL−kR)² / (k(n−k)), proportional to the decrease in squared error. Compare with integer cross-products. Break ties by earlier feature then lower cut. Add one eighth of each leaf's residual mean, rounded to nearest even in units of 1/256 of a cell. Input features lie between 0 and 65,535. Use signed 64-bit residual sums and Python integers for larger products. Training and inference use integer operations. Generation, timing and statistical reporting can use floating point.

## Streams

Use NumPy 2.3.5 and [root, batch index, substream] for 32-world batches. Substreams 0–5 supply hidden fields, calibration boards, private forecasts, simulated futures, family and geometry respectively. Use the [generator](../../binary/world136.py) on the same 24 × 24 torus throughout. The new synthetic families start with a smooth field, a shared sign relationship and local reversals of the vertical sign. Geometry is never an input to the model.

| Stream | Root | Worlds | Use |
|---|---:|---:|---|
| Train | 18600136 | 8,192 | Random mix of scattered, square and multiple small patches |
| Practice, stress | 16600136, 16600137 | 128 each | Training mix and new shapes |
| Scattered | 23600000 | 4,096 | 36 uniform distinct exceptions |
| Novel | 23600001 | 4,096 | New shapes, all with 36 exceptions |
| Single | 23600002 | 2,048 | One uniform exception |
| Patch | 23600003 | 2,048 | One translated 6 × 6 square |
| Familiar | 23600004 | 1,024 | Original 129 global and smooth mixture |
| Transfer | 23600005 | 1,024 | Original 129 irregular Voronoi regions |

Training probabilities are 1/2 for scattered, 1/4 for a square, 1/4 for several disjoint 2 × 2 squares. Uniform choices within those families are 1, 9, 16, 25, 36, 49 or 64 scattered sites, square side 2 through 7, or 2, 4, 6, 9 or 12 small squares. Novel worlds independently draw among a 2 × 18 band in either orientation, four separated 3 × 3 squares and one irregular region grown by adding a uniformly chosen free four-neighbor site at each step. These families appear in stress practice and are absent from fitting.

## Eight primary checks

Score all 9,216 cells across 16 self-fed steps. Count the difference in wrong cells for each paired world. Lower is better. **Require all eight checks.**

1. In scattered worlds the selector must beat original and fallback separately by more than two paired standard errors.
2. In novel worlds apply those same two checks.
3. In single, patch, familiar and transfer separately, require at most 101% of fallback's aggregate errors.

For the four required gains, let S be the sum of control minus selector errors, V their sum of squares and n the number of worlds. Require S > 0 and (n−1)S² > 4(nV−S²). The four 1% caps are sample guards. They do not guarantee equivalence in the population. A tie misses a required gain. No change of model or threshold after scoring.

Report how often the maps differ, how often switching helps or hurts and how many of fallback's losses the model catches. Sum the per-world minimum of the two errors for a scorer-only oracle. The fraction recovered is net errors saved over fallback divided by errors fallback could have avoided with perfect choices. It may be negative. Report no fraction when there is no room for improvement.

## Secondary comparisons

* **Basic** uses the same training pairs and trees but only the 14 post-observation public counts and geometry features. **Free** learns to choose original or count even where the cluster rule would have forced original. This changes both the options and training pairs. The primary selector has 49 features. Exact names and fitted trees are in [model.json](model.json).
* **Observation budget.** Train a separate value estimate on all training worlds for the errors avoided by using the fifth board under fallback instead of completing after four. Use only the first four observations to rank a group of 32 worlds and commit to spending 24 observations. Break ties by earlier index. Score fallback on four boards for the other eight. The paired evaluator still generates all replies for the controls. The exact expected error of a uniformly random allocation is 3/4 of five-board fallback plus 1/4 of four-board fallback. Compute paired standard errors over 32-world cohorts because decisions share the quota. This comparison uses neither the post-reply selector nor extra observations.
* Report perfect paths, link errors, subgroup effects and CPU costs separately. Uncertainty is across worlds conditional on one fit. No correction across the series or secondary measures.

## Freeze and verification

[Training](../../binary/train136.py) used 5,008 distinct original/fallback pairs and 7,418 distinct original/count pairs. The pilot showed one of four required practice gains, against original on the training mix. In stress practice only four worlds had distinct primary choices. The model and these results are saved before scoring the final streams.

From the repository root, with Python 3.12 and NumPy 2.3.5, run the checks below. The reference replay reconstructs 134's question from both controls, checks map completion against all six 135 strategies, traverses the trees row by row and forecasts each chosen map with the unpacked 110 graph. It shares features, training arithmetic, generator and metric definitions. The digests exclude environment and timing.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for n in 130 133 134 135 136; do
    python -m unittest discover -s binary -p "test_*${n}.py"
done
python binary/train136.py results/136-selector --audit --reference
python binary/run136.py results/136-selector --pilot --audit --reference
python binary/run136.py results/136-selector --audit --reference
~~~

For first runs omit both audit flags. The [evaluator](../../binary/run136.py) reads the fitted model in the destination and refuses to overwrite scores.
