# 150 · Can a slow map help finish a drawing?

[149](../results/149-move/report.md) found useful transfer for individual dots, with little gain left by the seventh dot. Recognition of complete drawings did not improve. Here we start with the [local model from 146](strokes146.py), the stronger baseline on finished pictures, and let a slow memory choose eight examples out of 128 as it draws. The main test is recognition from a blank page across sixteen new sets of examples.

## Two update rates

**Fast.** Decide one dot at a time, in reading order. At each position count examples matching the current pattern of 0, 2, 4, 7 and 10 earlier neighbors, in that order. Start with ink probability 0.2. At level j compute

~~~math
p_j = \frac{k_j + t_j p_{j-1}}{n_j+t_j}, \qquad t=(1,4,4,6,8).
~~~

Here n is the total weight of matching examples and k their ink weight. Round half up at each level to an integer in millionths. Clip the final probability to [0.002,0.998]. Draw ink if the supplied uniform threshold is strictly below it.

**Slow.** After every four complete rows, count ink in each completed 4 by 4 tile. The summary grows by one row of seven counts. Compare it with the same completed tiles in each training sketch by summing absolute differences. The [model](bands150.py) never uses the unfinished band in this comparison. Hold the resulting weights fixed for the next 112 dot decisions. The six useful updates follow rows 4, 8, 12, 16, 20 and 24. The three selectors use the fast model alone for the first four rows.

**How the map changes a decision.** Compare the generated map to the same completed cells of the 128 training sketches. Select the eight smallest distances. Each selected sketch now contributes one vote when its local pattern matches. The other 120 contribute none for this band. Ties use a random rank per sketch fixed before drawing. The same order applies to all selectors and refreshes of that attempt. A map can influence a future stroke through the selected examples without supplying future dots from the generated page.

**Why a larger pool?** In the [development pilot](../desk/150.md) strongly weighting just two of eight examples led to many near matches. We fixed a larger pool and a selection of eight before the held-out run. This is a lookup over the model's stored sketches. The experiment does not test compression or a learned plan of the entire animal.

## Comparisons

| Method | Which examples vote |
|---|---|
| Full 128 | All 128 at weight one each, the original 146 model at this size |
| Fast only | All 128 at weight 1/16 each, for a total weight of eight |
| Fixed eight | First eight of the permuted pool throughout, the original 146 small model |
| Ink by band | Eight nearest by the total ink of each completed four-row band, ignoring left-to-right location |
| Shuffled map | Eight nearest by map, but assign their votes to different sketches |
| Fast + map | Eight nearest by the spatial map itself |

For fast only, multiply smoothing weights by 16 instead of dividing counts. This implements the same probabilities with integer arithmetic. The shuffled control shifts selected indices by 64 modulo 128 within the randomly permuted pool. It can accidentally pick some of the same sketches. All paths share thresholds but use their own earlier dots. The first band must be identical across fast only and the three selectors. Full 128 and fixed eight must independently match 146 pixel for pixel from the very first dot.

## What counts as improvement

All drawings finish before the [unchanged 15-neighbor judge](judge146.py) sees them. Every attempt counts, including blanks and ties. Only an unambiguous correct animal label earns credit. Judge scores never guide generation. The [sheet](sheet150.py) shows attempts one and two of the first training set per animal and method, regardless of the scores.

The [primary comparisons](score150.py) are fast + map against each of the five controls. Measure paired gains and losses for identical thresholds. Repeat on the same denominators after withholding recognition credit independently in each method for every close match. The [copy check](audit150.py) uses [147's maximum ink intersection over union](overlap147.py) against the full pool of 128 training sketches even for fixed eight, giving all methods equal opportunity for a match, allowing a shift of up to one dot in each axis. A score of 0.50 or more triggers the penalty. Ink moved off the page still counts in the union. This is a conservative screen for resemblance. It cannot establish the origin of a fragment.

Pool the ten animals in each training set to obtain one paired difference per set. Each of the ten primary comparisons must show a positive total gain, more positive than negative sets, and a two-sided exact sign test p ≤ 0.05 on nonzero set differences. If any requirement fails, the evidence for a spatial benefit is inconclusive. The [review](../desk/150.md) records the decisions before the full run.

Signs across animals, changes of selection, duplicates and resemblance to equally sized unused banks are diagnostics. Report unused and training flags together. A removed hit still counts in the denominator. Sets use disjoint rows and new random grids but share the ten classes and one imperfect judge. Results speak to these drawing conditions. Broader transfer and knowledge of parts would need separate tests.

## Reproduction

Use the original ten Quick, Draw! arrays with Python 3.12, NumPy 2.2.6 and Pillow 13.0.0. Each species has its original permutation seed 0–9. Values of at least 100 count as ink. Ranges are half open. The [runner](fastslow150.py) splits the training and unused ranges into consecutive groups of 128.

| Setting | Development smoke | Full evaluation |
|---|---|---|
| Training rows | [1400,1656) | [78148,80196) |
| Unused bank rows | [1656,1912) | [80196,82244) |
| Judge reference rows | [1040,1072) | [71656,75752) |
| Training sets | 2 | 16 |
| Attempts per animal and set | 6 | 80 |
| Threshold seed base | 150500 | 150000 |

Add ten times the zero-based set index and the zero-based animal index to the seed base. Add 1000 to that seed for tie ranks. The full run generates 12,800 images per method, 76,800 in total. Smoke uses older development rows and does not count toward the verdict.

From the pinned root with fresh output folders, run

~~~sh
python -B -m unittest -v binary/test_*14[6789].py binary/test_*150.py
python -B -m binary.fastslow150 --folder "$QUICKDRAW_FOLDER" --out runs/150-smoke --smoke
python -B -m binary.fastslow150 --folder "$QUICKDRAW_FOLDER" --out runs/150-full
~~~

Publish the full summary.json, generated-only drawings.png and report. Keep human sketches, individual neighbor identities, paths, weights and logs local.
