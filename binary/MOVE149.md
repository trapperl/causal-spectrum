# 149 · Can the model reuse a pattern in a new place?

[148](../results/148-influence/report.md) showed that individual training sketches influence nearby dots. Here we test whether seeing a pattern elsewhere helps predict a real artist's next dot. This is a change to the drawing model. It introduces a shared prediction, refined by the exact arrangement of earlier dots.

**What moves?** We study natural translations. A pattern in a fresh sketch must match one seen at a distant position in training, with no match at or near its new position. We score what the person drew after that pattern. We do not transplant a picture or supply the correct next dot. A match refers to ten binary dots, which can be part of many shapes.

## Where the model can use distant evidence

The [geometry](remote149.py) uses the same ten earlier neighbors as [146](strokes146.py), in reading order. The farthest offsets are three left, two right and two up. There are 598 positions per page where the whole pattern fits. At a proposed next dot, apply all of the following conditions.

1. The ten earlier dots fit on the page, with at least one inked and one blank.
2. In all eight training sketches combined, the exact pattern has **zero** occurrences in the square of radius six around the proposed dot. Even padded border matches count against this condition.
3. At least one complete occurrence exists at a distance of seven or more horizontally or vertically. Its ten neighbors and center cannot overlap the probe footprint.
4. At least one other distant, complete pattern differs in arrangement but matches the left and upper dots and the total number of inked neighbors.

Everything needed to choose a probe is available from training and the current prefix. Off this common set of probes every method returns the original local prediction at that prefix. In free drawing each method must use its own prefix, so their eligible positions can diverge.

## A shared prediction with a more specific correction

At each probe, count all distant full patterns from the same animal that agree on the left and upper dots and total ink. Let N be their count and K the number followed by ink. Of these, n patterns agree on **all ten** dots and k of those were followed by ink. The coarse group includes the exact matches. No other animals supply counts.

| Method | Prior probability of ink | Purpose |
|---|---|---|
| Local | No additional prior | Original position-specific learner |
| Full coarse | f = (K + 1) / (N + 2) | Use all the coarse evidence |
| Coarse + exact | (k + 4f) / (n + 4) | Refine the same estimate using exact matches |
| Plain exact | (k + 1) / (n + 2) | Check reliance on exact matches alone |
| Matched coarse | (nK/N + 1) / (n + 2) | Give coarse evidence only n effective trials |
| Fixed half | 1/2 | Check how much a generic adjustment helps |

[The implementation](translate149.py) calls the refinement `exact` in the output and the unrefined exact prior `plain`. Four is the existing smoothing weight at 146's two- and four-neighbor levels. A single match gets one fifth of the refined prior's weight. With four matches their ink frequency and the broad estimate receive equal weight. These are overlapping counts, so the formula is a smoothing rule, not an assumption of independent samples.

Form each prior as one integer ratio. Round half up at scale 1,000,000. Blend the rounded prior equally with 146's local parent, again rounding half up, then apply 146's final update. The final local table has no observations on eligible probes, leaving only clipping to [0.002, 0.998]. The shared estimate can sharpen or soften the local forecast.

## Three different questions

**1. Does the next dot become more predictable?** Use the original human prefix at every position. The [primary score](score149.py) is negative log probability of the actual next dot in bits, averaged over eligible dots within each animal, then equally over the ten animals. Lower is better. The refinement must save bits on average against **both** local and full coarse. Each comparison must cover all ten animals, have more positive than negative animal gains, and pass a two-sided exact sign test at p ≤ 0.05 across animals, omitting zero differences. Otherwise call the evidence inconclusive. The full coarse comparison tests the contribution of arrangement. The thousands of dots are dependent.

Also report entire-page scores, Brier scores, ink and blank outcomes, counts of contributing sketches, coverage and support bins. Keep the three additional priors as diagnostics. For the omission diagnostic, remove one exact occurrence uniformly while holding the coarse estimate and local tables fixed. Average the losses of the possible removals according to how many end in ink or blank. With only one exact match removal disables transfer entirely. Report that group separately. This isolates a contribution to the prediction rule, without editing a training image.

**2. Does it continue a line?** [Generate seven horizontal dots](continue149.py) at every eligible start with room, first using the human prefix and then feeding each method its own output. Recheck the gate at every step. Use paired random thresholds. Report error counts relative to the human drawing overall, for the last six dots, and by step. Include how many later probes qualify and the number of perfect runs with and without an ink requirement. Overlapping continuations are descriptive. Agreement with a single random completion is distinct from probability calibration.

**3. Are whole drawings more recognizable?** [Draw from blank paper](draw149.py) with the first three methods and matched thresholds. Score all 80 attempts per animal per method using the [unchanged 15-neighbor judge](judge146.py). Count blanks and rejected drawings as misses. Report paired gains and losses, gate use, and changes against local. Show [attempts one through three](sheet149.py) from every animal regardless of outcome. Judge scores never guide generation.

Only the first question determines support. The other two can go in the opposite direction. The data cover one set of eight training sketches per animal. Results concern patterns of earlier dots and do not establish whole-part transfer or semantic understanding. The [design review](../desk/149.md) records how a pilot on separate development examples motivated the full coarse comparison before the evaluation.

## Reproduction

Use the original ten local Quick, Draw! arrays and the 146 picture environment with Python 3.12, NumPy 2.2.6 and Pillow 13.0.0. All ranges below refer to per-species permutations with seeds 0–9 and exclude the upper bound. Keep the same ink threshold of 100.

| Setting | Development smoke | Full test |
|---|---|---|
| Training | [1400,1408) | [1400,1408) |
| Queries | [1384,1400) | [77892,78148) |
| Judge | [1040,1072) | [71656,75752) |
| Continuation seed base | 149000 | 149200 |
| Drawing seed base | 149100 | 149300 |
| Attempts per method per animal | 6 | 80 |

Add the animal index to each seed base. The [runner](move149.py) first replays the original eight-sketch batch through [148's verifier](replay148.py). Only the full pass certifies that batch against the 146 digest and the original 404/800 local score by animal. The new local forecasts and blank-page samples must also match 146 exactly on the new inputs and thresholds.

From the repository root with fresh output folders, run

~~~sh
python -B -m unittest discover -s binary -p 'test_*14[6789].py' -v
python -B -m binary.move149 --folder "$QUICKDRAW_FOLDER" --out runs/149-smoke --smoke
python -B -m binary.move149 --folder "$QUICKDRAW_FOLDER" --out runs/149-full
~~~

Return only the aggregate summary, the generated-only comparison sheet and the report. Keep paths, source sketches, human prefixes, completions of private images and all learned tables local.
