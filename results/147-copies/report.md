# 147 · Are the drawings near copies of the training examples?

**What was tested.** The copying test concerns a local count learner. It cannot establish whether a model that learns interchangeable parts would copy drawings.

**They resemble the examples, but they are not close copies.** With eight sketches of an animal to learn from, the local learner's drawings lean toward those eight, for all ten animals. None of its 800 drawings reached the close-match line, so all 404 recognizable ones remain. A learner taught a single sketch crossed that line 80% of the time, so the check can catch simple copying.

[Summary](summary.json) · [Request](../../requests/147-copies.md) · [Design](../../binary/COPIES147.md) · [Agreed rules](../../desk/147.md) · [The drawings, from 146](../146-pictures/report.md)

| Question, local learner at 8 examples | Rule agreed before the run | Result |
|---|---|---|
| **Do drawings lean toward the training sketches?** | Positive average gap, p ≤ 0.05 over ten animals | **Yes.** +6.6 points of overlap, 10 of 10 animals, p = 0.002 |
| **Are any close copies?** | At least 50% ink overlap, allowing a one-dot shift | **None in 800.** Highest 45% |
| **Can close copies explain its lead in 146?** | Count every close match as a miss | **No.** Both leads remain in full |

Overlap is shared ink divided by all ink in either picture. The score for a drawing is its best match in a set of sketches.

## Resemblance

Average best overlap at 8 examples, without shifting.

| | With the 8 training sketches | With 8 unused sketches | Gap |
|---|---:|---:|---:|
| **Local learner's drawings** | 32.0% | 25.3% | **+6.6** |
| New sketches by people | 30.4% | 30.4% | 0.0 |
| Learner taught one sketch, against its own source | 54.4% | 22.7% | +31.6 |

The unused figure averages eight separate sets of eight. People's sketches show no gap, so the training sketches were not unusually typical.

**The lean fades as examples increase.** This is the gap after subtracting the human gap, in points, with the number of animals above zero.

| | 8 examples | 32 examples | 128 examples |
|---|---:|---:|---:|
| **Local** | **+6.6** (10) | +1.9 (10) | +0.2 (7) |
| Target pooled | +3.4 (10) | +1.1 (10) | 0.0 (6) |
| Nine animals | +3.7 (10) | +1.3 (10) | +0.1 (5) |
| Shuffled | +3.4 (10) | +1.1 (10) | −0.2 (3) |

Every method has p = 0.002 at 8 and 32 examples, and none is supported at 128 (p from 0.34 to 1). With a one-dot shift allowed, local's gap is +4.6 at 8 (10 animals, p = 0.002), +0.9 at 32 (8 animals, p = 0.11) and 0.0 at 128.

Local at 8, by animal: giraffe +8.6, frog +8.0, butterfly +7.4, elephant +7.0, fish +7.0, bird +6.7, rabbit +6.0, dog +5.6, cat +5.4, horse +4.6.

## Close matches

**What the check can catch.** 160 separate learners each saw one sketch and drew ten times.

| Best overlap, one-dot shift allowed | ≥ 40% | **≥ 50%** | ≥ 60% | ≥ 80% |
|---|---:|---:|---:|---:|
| Learner taught one sketch, against its source | 97.9% | **80.4%** | 16.2% | 0% |
| The same drawings, against 8 unused sketches | 0.03% | **0%** | 0% | 0% |
| **Local at 8, against its training sketches** | 4.6% | **0%** | 0% | 0% |
| Local at 8, against 8 unused sketches | 0.1% | **0%** | 0% | 0% |
| People, against the same 8 training sketches | 15.1% | **1.3%** | 0% | 0% |

If 1 in 20 of local's drawings had followed one sketch as closely as those single-sketch learners did, about 32 would have been flagged. None were.

**Across all 9,600 drawings,** three matched a training sketch of their own animal at 50%, all from local at 128 examples. That is 0.4% of its 800, the same rate as against unused sketches. Adding the nine donor animals' sketches for the two methods that use them raises the total to 95, mostly from the much larger set to match against. None reached 60%, and there were no exact matches.

## Recognition after removing close matches

Drawings recognized, of 800, with each close match counted as a miss. The second figure in the last two rows also removes matches to donor sketches.

| | 8 examples | 32 examples | 128 examples |
|---|---:|---:|---:|
| **Local** | **404 → 404** | 344 → 344 | 308 → 307 |
| Target pooled | 240 → 240 | 269 → 269 | 235 → 235 |
| Nine animals | 281 → 281, 281 | 236 → 236, 234 | 234 → 234, 231 |
| Shuffled | 197 → 197, 197 | 198 → 198, 194 | 157 → 157, 151 |

| Local at 8 examples against | Lead in 146 | Same penalty for both | Penalty for local only |
|---|---:|---:|---:|
| Nine animals at 8 | +123 | +123 | +123 |
| Local at 128 | +96 | +97 | +96 |

Among pairs where neither drawing was flagged, only local at 8 was recognized in 181 and only nine animals in 58. Against local at 128 it was 190 and 95.

**A stricter line does not change this.** At 40%, 37 of local's drawings at 8 examples are flagged and 23 of those were recognized, against 0.4 expected by chance. That leaves 381, still ahead of the full 281 and 308.

## What this says about learning

- **The drawings are not explained by copying whole sketches.** The learner made pictures an independent judge could name that do not closely match any one example.
- **It does carry over more than the general look of the animal.** The lean could come from shared position, style or pieces of particular sketches. This run cannot separate those.
- **It does not show understanding.** A mix of fragments from several sketches could pass this check.
- **The drop from 404 to 308 is still unexplained.** Close copying is not the reason. Averaging many different poses into a blur is one possibility, and it has not been tested.

## Run

- Code `055a49aace56e3175b43051f0ea812aa2c764f07`. Python 3.12.3, NumPy 2.2.6, CPU only, one thread.
- All 9,600 drawings from 146 were remade. All three digests, every animal's scores and all paired gains and losses matched before anything new was measured.
- All 29 tests and the smoke pass succeeded, with none skipped. One run, no retries.
- 1 minute 10 seconds in total, 65 seconds for the full audit. Peak memory was 0.26 GB. Local output was under 1 MB.
- Seeds and rows were as requested. No sketches, nearest matches or per-drawing scores were saved.

## For the next design

1. **Replace one training sketch at a time,** as agreed for a yes. If a drawing changes mostly where that sketch had ink, this would show how much each example contributes.
2. **Check for borrowed pieces.** Compare regions of the page, since whole-picture overlap can miss a copied head or leg.
3. **Test the blur explanation directly,** with training sketches that share a pose against the same number that do not.

## Limits

One set of training sketches per animal and size, ten animals and one judge. The 50% line was chosen after a small pilot on other sketches, before any 146 drawing was measured. The single-sketch learner is the easiest copying to catch. A learner with eight sketches could follow one more loosely and stay below the line. The local drawings also overlap less with unused sketches than people's do, 25% against 30%, so stray dots may lower all of their scores. Larger shifts, resizing, flips and copied parts were not checked. Only the first row of the first table was the primary test. No correction was made for multiple comparisons.

Sketches come from the [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) by Google, Inc., under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They stay on the owner's machine.
