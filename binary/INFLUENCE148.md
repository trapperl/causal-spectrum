# 148 · How much does one sketch influence a drawing?

[147](../results/147-copies/report.md) measured resemblance. Here we intervene. When two training sketches use the same amount of ink in a region, does replacing the one that more closely resembles the generated region change more of the drawing there? Can we see that influence even at dots where the ink count stays constant?

## The intervention

[Replay](replay148.py) the eight-example batch of [146](../results/146-pictures/summary.json) with the original code. Require a byte-identical digest across all four methods and the original local judge counts for every animal (404 of 800 overall). From here on, study only the local learner. Its five tables count ink by position and by 0, 2, 4, 7 or 10 earlier neighboring dots. It learns from exactly eight examples of one animal. The judge never selects outputs.

[Refit](paired148.py) those tables after swapping one sketch at a time. Use the same four fresh sketches in each of the eight slots, always starting with the original eight. Each comparison between removing sketch A and removing sketch B uses the same incoming sketch and identical random thresholds at every dot. With 80 draws per animal and ten animals, this gives 320 refits and 25,600 redraws in each condition.

- **Free drawing** starts from blank paper and feeds its own new dots into later decisions.
- **Fixed history** supplies the original generated dots before every decision. A change here means a direct response to refitting at that position. These predictions do not form a new coherent drawing. The first difference must coincide with the free path, including the case where neither changes.
- **Position only** uses the zero-neighbor table alone. At a dot with k ink examples its probability is (k + 0.2) / 9, with the original integer rounding and clipping. Use its own original drawing as the baseline.

Self-replacement and reversed training order must reproduce the baseline. Summary counts split differences from the original into dots changed on both paths, only in free drawing, or only with fixed history. A later decision can also cancel an earlier effect.

## Scoring

Use the [agreed rule](../desk/148.md) and [integer comparisons](measure148.py) below.

1. Divide each image into sixteen disjoint 7 by 7 tiles. At each location, take unordered pairs of nonidentical source tiles of equal positive ink count. Compare their overlaps with the original generated tile. Skip empty generated tiles and equal overlaps. For equal source ink counts, the larger intersection also has the larger Jaccard similarity.
2. For each replacement count flipped dots only where **both real sources and the replacement agree**, whether ink or blank. The training ink count there stays unchanged under either swap. The position-only model must change zero such dots. In a free drawing, changes can propagate from outside the tile.
3. Sum changes over the four replacements for each removal before comparing. A win means more changes for the closer source. Fewer means a loss. Retain ties, including two zero counts. One comparison is one original draw, tile and unordered pair. Opportunities count eligible dot locations across replacements for those comparisons. They can overlap across pairs.
4. Repeat with eight unused same-animal sketches assigned to the same slot numbers. Only the choice of pairs and closer direction use these templates. The mask always uses the real sketches and the actual replacement. Template coverage may differ.
5. Each animal scores (wins − losses) / (wins + losses + ties). Give animals equal weight. Require both a positive mean free score and a positive mean difference from the unused templates. Each also needs all ten animals represented, more positive than negative animal effects and a two-sided exact sign test p ≤ 0.05 across animals, omitting zero effects. Otherwise call the evidence inconclusive. Failed integrity checks invalidate the run.

The sign tests describe consistency across these ten classes. The draws and overlapping tiles are dependent. We reuse the same small training sets throughout. A positive result would show that nearby context from individual examples matters. It cannot establish copied fragments, semantic knowledge of parts, or transfer to new locations.

## Additional measurements

- **Ink contrast.** At a position containing both ink and blank examples, compare output ink rates after removing a blank versus removing ink. Average within each group, then over replacements, draws, eligible positions and animals. Count eligible positions separately for real and unused templates. Even a position-only learner can pass this check. With fixed history the direction for real sources must be nonnegative at every comparison.
- **Different drawings.** Keep each eligible closer-match decision but compare it with the responses on every other random grid for the same animal, tile and pair. This describes how much of the association persists across draws. It is exploratory.
- **Regional leaders.** Within each nonempty generated tile count all flipped dots summed across replacements for each slot. Count distinct slots that lead outright in at least one tile per drawing. This includes changed-count dots. Different leaders do not prove a collage.
- **[Comparison sheet](sheet148.py).** Show attempt one and replacement one, decided in advance. The original and all eight alternatives are generated. Orange marks removed ink and blue marks added ink. The sheet shows all changes, including those outside the primary mask.

## Reproduction

Use Python 3.12, NumPy 2.2.6 and Pillow 13.0.0 in the existing picture environment. The input is the same ten local Quick, Draw! arrays as 146. See [the original split](PICTURES146.md). Use each species' permutation seed 0–9, original threshold seeds 146200–146209, and donor shuffle 146031 for replay. The local examples are permutation rows [1400,1408). Reserve [77880,77884) for replacements and [77884,77892) for unused templates after 147. Smoke uses two replacements and eight templates at [1374,1376) and [1376,1384), six draws and seeds 146100–146109. Smoke does not certify the original digest.

From the repository root, with fresh output directories and QUICKDRAW_FOLDER set locally, run

~~~sh
python -B -m unittest discover -s binary -p 'test_*14[678].py' -v
python -B -m binary.influence148 --folder "$QUICKDRAW_FOLDER" --out runs/148-smoke --smoke
python -B -m binary.influence148 --folder "$QUICKDRAW_FOLDER" --out runs/148-full
~~~

The [runner](influence148.py) writes summary.json and changes.png. Keep the raw arrays, source sketches, paths and logs local. Only the full aggregate results and generated comparison sheet accompany the report.
