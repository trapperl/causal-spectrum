# 147 · Does the learner redraw its examples?

[Agreed design](../desk/147.md) · [Original experiment](../results/146-pictures/report.md) · [Replay](replay147.py) · [Audit](copies147.py)

With eight examples of each new animal, the local learner in 146 made 404 recognizable drawings out of 800. At 128 examples it made 308. That reversal is compatible with several explanations, including reproducing a few familiar images and averaging incompatible shapes. Here we test resemblance to particular training images.

## Preserve the drawings and the judge

Recreate the four learners and every one of the 9,600 attempts using the original code and the original threshold grids. For each budget, require the [saved](../results/146-pictures/summary.json) batch digest, all ten species' scores, overall scores and paired gains and losses against aligned sharing. A mismatch stops the study before any new analysis. The unchanged 15-neighbor judge is independent of the comparison banks. There is no selection or tuning on the new rows.

## Distinguish training preference from a close match

The [overlap scorer](overlap147.py) compares binary ink masks. Jaccard similarity is shared ink divided by union ink. For a query q and reference set R let M(q,R) be its largest similarity to an element of R. Blank queries receive zero. Integer scores are rounded down to millionths. This preserves the boundary of every percentage threshold below.

For each target training set T of size n, build eight unused sets U of size n for the same animal. Calculate the following quantity separately for each generated drawing and each fresh human drawing.

~~~text
gap(q) = M(q,T) − mean over eight sets j of M(q,U_j)
animal effect = mean generated gap − mean human gap
~~~

A larger pool gives more chances for an accidental match, so take the maximum separately within each set before averaging. The human subtraction adjusts for a particular reference set that happens to represent its species well. It does not eliminate every difference between generated and human drawings.

**Primary measure.** Local learner, eight examples, unshifted ink. Require a positive mean animal effect and a positive majority with two-sided exact paired sign p ≤ 0.05 across the ten animal effects, ignoring ties. The unit is one animal, since many drawings share the same examples. Other budgets, methods and shifted comparisons are diagnostic. These are existing outputs and one training subset per animal. The finding is conditional on the chosen drawing task. A positive result can reflect general style or position learned from the sample.

**Near matches.** Also maximize over all nine translations by up to one dot per axis, including zero. Count ink moved outside the page in the union. No wrapping. Flag a drawing when this maximum is at least 0.50. Compare 0.40 and 0.60 as sensitivity checks. Report 0.80, 0.90 and 1.00 separately. Only a fixed, nonblank 1.00 is an exact whole-image match. The supplied [single-source control](tracer147.py) draws ten times from each of 16 one-sketch local learners per animal. Compare the 1,600 outputs with their own individual source and with eight unused banks of eight. This measures sensitivity to noisy reproduction by this drawing rule. It does not estimate the fraction of ordinary outputs copied. A development pilot on other rows motivated changing 0.80 to 0.50 before scoring any 146 drawings.

**Recognition after penalties.** In every arm count a flagged correct drawing as a miss. Keep the original denominator, 800 attempts. Also give the conditional rate for the unflagged subset. Repeat the penalty using each unused bank. Subtract the average accidental loss from the observed loss. For the main comparisons apply the same target-bank test to all methods. For aligned and shuffled sharing also check the union of target and donor flags, reusing one matched unused donor bank across all eight unused target banks.

For local at eight versus local at 128 and aligned at eight, report both penalized scores and the paired outcome when neither drawing is flagged. Also compare penalized local against the original, unpenalized alternative. If this last margin stays positive, even treating every flagged local recognition as copying cannot account for its whole advantage under this definition. A lost lead alone is insufficient evidence for copying.

## Data separation

Use [146's original order](strokes146.py), the index of the animal as the permutation seed, and ink threshold 100. Intervals below exclude the upper endpoint. No new sketches or identifiers go into the public report.

| Purpose | Full permutation rows per animal | Smoke |
| --- | --- | --- |
| Target and donors | 1400 through 2423, target takes first 8, 32 or 128 | [1400,1432) |
| Single-source positive controls | [3000,3016) | [3016,3017) |
| Original recognition bank | [71656,75752) | [1040,1072) |
| Fresh human queries | [75752,75832) | [1080,1086) |
| Eight unused target banks | [75832,76856), prefixes of eight 128-row blocks | [1086,1342), blocks of 32 |
| Unused donor references | [76856,77880) | [1342,1374) |

Only the other nine species supply donor references, 9,216 images total per target. The same number of unused donor images controls for the larger bank. The positive control uses separate rows in the legacy picture training range, outside the 146 transfer learner's examples. Its seed is 147300 + 16 times the animal index + source index. Smoke uses 147100 as base and three attempts per source. Drawing replay seeds are 146200–146209, smoke 146100–146109. The shuffle seed remains 146031.

## Run

Use the existing 146 picture environment with Python 3.12, NumPy 2.2.6 and the ten original .npy files. CPU only. No model archive or GPU required. From the root, choose new output directories.

~~~sh
python -B -m unittest discover -s binary -p 'test_*147.py' -v
python -B -m binary.copies147 --folder "$QUICKDRAW_FOLDER" --out runs/147-smoke --smoke
python -B -m binary.copies147 --folder "$QUICKDRAW_FOLDER" --out runs/147-full
~~~

Only summary.json is saved per run. In each distribution, counts in at_least_percent divide by train_n or unused_n, respectively. The latter includes every comparison bank. In target_recognition, divide retained_right by attempts to compare penalized scores. The rate_if_retained field has a different denominator. Read the raw, human-adjusted, and near-match results together. The test cannot rule out copying fragments, transformations outside the shift range or other kinds of memorization.
