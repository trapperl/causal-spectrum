# 148 · Which training sketches influence which regions of a drawing?

**What was tested.** This study traced the effects of replacing examples in a local count learner. It did not test a learned representation of parts.

**Nearby shape matters, and it can be traced to particular sketches.** In a region of a drawing, replacing the training sketch that fits it better changed more of the drawing than replacing one that fits it less well. This held for all ten animals, counting only dots where the number of sketches with ink stayed the same. A learner that ignores shape changed none of those dots.

[Summary](summary.json) · [Request](../../requests/148-influence.md) · [Design](../../binary/INFLUENCE148.md) · [Agreed rules](../../desk/148.md)

| Requirement agreed before the run | Result |
|---|---|
| Positive average score, sign p ≤ 0.05 over ten animals | **Met.** +0.134, 10 of 10, p = 0.002 |
| Higher than unused sketches, by the same rule | **Met.** +0.134 above them, 10 of 10, p = 0.002 |
| Position-only learner changes none of the scored dots | **Met.** 0 changes |

**Verdict: supported.**

## What was done

The local learner studies eight sketches of an animal. We replaced one at a time with a new sketch and redrew with the same random numbers. Eight slots, four replacements, 80 drawings and ten animals give 25,600 redraws.

Each drawing is split into 16 regions. In each region we took pairs of training sketches with equal ink there, and asked which one looked more like the drawing. The closer one **wins** if replacing it changes more dots than replacing the other. Only dots where both sketches and the replacement agree are counted, so the ink count at those dots never changes. The score is (wins − losses) / all comparisons, with ties included.

## Main result

| | Closer sketch wins | Loses | Tie | Wins, leaving out ties | Score, animals weighted equally |
|---|---:|---:|---:|---:|---:|
| **Free drawing (primary)** | 2,389 | 1,496 | 2,374 | **61.5%** | **+0.134** (10 of 10) |
| Free drawing, unused sketches | 2,023 | 2,015 | 2,419 | 50.1% | 0.000 (5 of 10) |
| **Fixed history** | 1,455 | 822 | 3,982 | **63.9%** | **+0.094** (10 of 10) |
| Fixed history, unused sketches | 1,162 | 1,161 | 4,134 | 50.0% | −0.001 (5 of 10) |
| Position only | 0 | 0 | 6,200 | | 0 |

- **Free drawing** starts from blank paper, so one changed dot can affect later ones. **Fixed history** shows every decision the original drawing's earlier dots, which leaves only the direct effect.
- **The direct effect is there without knock-on changes.** It is supported by the same rule, with p = 0.002 both alone and against unused sketches.
- **It is a lean, not control.** Replacing the closer sketch changed 18,585 scored dots, against 15,594 for the other, or 19% more. With fixed history it was 5,780 against 3,998, or 45% more. Over a third of comparisons were ties.
- **It belongs to the particular drawing.** Matching each comparison to the changes in the other 79 drawings of that animal cut the score to +0.011 (7 of 10 animals, p = 0.34).

## Each animal

Scores, with the number of comparisons.

| | Free | Unused sketches | Comparisons | Unused comparisons | Fixed history | Fixed, unused |
|---|---:|---:|---:|---:|---:|---:|
| Bird | +0.128 | −0.142 | 345 | 260 | +0.128 | −0.073 |
| Cat | +0.060 | +0.048 | 597 | 625 | +0.055 | +0.045 |
| Dog | +0.119 | −0.038 | 277 | 948 | +0.090 | −0.013 |
| Frog | +0.125 | −0.026 | 730 | 929 | +0.099 | −0.027 |
| Horse | +0.109 | −0.026 | 367 | 607 | +0.049 | −0.033 |
| Elephant | +0.221 | +0.061 | 706 | 624 | +0.137 | +0.037 |
| Fish | +0.189 | +0.014 | 996 | 794 | +0.150 | −0.010 |
| Giraffe | +0.132 | +0.069 | 750 | 349 | +0.081 | +0.029 |
| Rabbit | +0.110 | +0.056 | 317 | 518 | +0.054 | +0.019 |
| Butterfly | +0.146 | −0.014 | 1,174 | 803 | +0.100 | +0.017 |

**Cat is the weak case.** It is barely above its unused sketches. All 800 drawings had at least one comparison, covering 4,248 of 12,800 drawing regions from 104 pairs of matching source regions.

## What changed overall

![One drawing per animal, and the same drawing after replacing each of the eight sketches](changes.png)

Attempt 1 and replacement 1 were chosen before the run. Every picture here is generated.

| Per redraw, of 784 dots | Free | Fixed history | Position only |
|---|---:|---:|---:|
| Dots changed | 37.6 | 18.9 | 22.8 |

- **Every redraw changed somewhere.** Of the dots changed in free drawing, 45% also changed with fixed history. The other 55% changed only in free drawing, so they came through earlier changes. Another 47,158 dots changed only with fixed history.
- **Ink contrast does not separate shape from position.** Removing a sketch with ink at a dot made ink there less likely, by 10.0 points in free drawing, 7.7 with fixed history and **11.2 for the position-only learner**. Unused sketches gave 0.3, 0.1 and 0.2. It covered 4,744 positions for the training sketches and 4,712 for the unused ones. This confirms the swap worked, and nothing more.
- **Different sketches lead in different regions, but this is not evidence of a collage.** On average 5.6 of the eight sketches had the largest effect in at least one region of a drawing. The position-only learner gave 5.8.

## What this says about learning

- **The learner uses the shape around a dot, not only how often that dot had ink.** That context can be traced to individual training sketches.
- **This fits [147](../147-copies/report.md).** Drawings lean toward the training sketches without closely matching any one. Here we see part of how that happens.
- **It does not show copied parts.** Many small influences could add up to this result without any head or leg being carried over whole.
- **It does not show knowledge of an ear.** The learner looks at ten nearby dots at a fixed place on the page. Nothing here tests whether it treats a shape as a thing with a name, or could use it somewhere else.

## Run

- Code `6d0deb7028d0013b274e411fa5e053dfc51b5b49`. Python 3.12.3, NumPy 2.2.6, Pillow 13.0.0, CPU only, one thread.
- The 146 batch for eight examples was remade exactly, with the same digest and the same local score for every animal, 404 of 800.
- Swapping a sketch for itself in the position-only learner, reversing the order of the sketches, and the first changed dot in both histories all checked out.
- All 44 tests and the smoke pass succeeded, with none skipped. One run, no retries.
- 39 seconds in total, 24 for the full study. Peak memory was 0.26 GB. Local output was under 1 MB.
- Seeds and rows were as requested.

## For the next design

The agreed next step after a yes is to **move a shape and see whether its influence follows.** One point to settle first: this learner keeps separate counts for every position, so a shape learned in one place has no direct effect in another. For the local learner the answer is close to known in advance. The question suits a learner that shares strokes across positions, such as target pooling in 146, with the local learner as the control.

## Limits

One set of eight sketches per animal, four replacements and ten animals. Regions, pairs and drawings overlap, so the thousands of comparisons are not independent. The test counts animals for that reason. The primary measure was chosen after a small pilot on other sketches, before these swaps were made. It applies only where two sketches have equal ink in a region, about a third of all drawing regions. Only the first two rows of the first table were the primary test. No correction was made for multiple comparisons.

Sketches come from the [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) by Google, Inc., under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only generated drawings are shown.
