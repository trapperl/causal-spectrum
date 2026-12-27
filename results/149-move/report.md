# 149 · Does a stroke pattern help the model draw at a new location?

**What was tested.** This study tested reuse of a supplied neighborhood of dots at other positions. The learner did not discover the neighborhood or prove that two parts were interchangeable.

**It helps predict the next dot, but the finished drawings were not more recognizable.** A pattern of ten nearby dots, seen only in distant parts of the training sketches, improved prediction on new human sketches for all ten animals. It beat both the local learner and the strongest control. Drawing from blank paper, the same method was recognized 370 times in 800, against 394 for the local learner.

[Summary](summary.json) · [Request](../../requests/149-move.md) · [Design](../../binary/MOVE149.md) · [Agreed rules](../../desk/149.md)

| Requirement agreed before the run | Result |
|---|---|
| Fewer bits per dot than the local learner, sign p ≤ 0.05 over ten animals | **Met.** 0.519 saved, 10 of 10, p = 0.002 |
| Fewer bits than the full coarse prior, by the same rule | **Met.** 0.036 saved, 10 of 10, p = 0.002 |

**Verdict: useful transfer of ten-dot patterns is supported for prediction.** Drawing was a separate check and does not support a gain.

## Prediction

A dot counts only if its ten-dot pattern never appeared at or near that place in the eight training sketches, but did appear at least seven dots away. There were 73,344 such dots, 3.7% of all dots, and every one of the 2,560 test sketches had some.

| Method | Where the extra evidence comes from | Bits per dot, lower is better |
|---|---|---:|
| Local | None | 1.312 |
| Fixed half | A constant 50% chance | 1.004 |
| Matched coarse | Similar patterns, cut to the exact pattern's sample size | 0.887 |
| Plain exact | The exact pattern alone | 0.850 |
| **Full coarse** | All patterns with the same left dot, upper dot and amount of ink | 0.830 |
| **Coarse + exact** | The same, refined by the exact pattern | **0.793** |

- **The arrangement of dots carries information to new places.** Coarse + exact and full coarse differ only in that. The saving is steady but small, 4.4%.
- **Most of the gain over local is not about arrangement.** Local expects too little ink at these dots, where people drew ink 57% of the time. A constant 50% chance already gives 59% of the saving, and full coarse gives 93%.
- **The exact pattern alone loses to full coarse,** for 9 of 10 animals. There were usually only 2 exact matches, against 49 to 86 in the coarse group.
- **More matches helped more.** The saving over full coarse was 0.029 bits with one match, 0.038 with two to four, and 0.043 with five or more (9 of 10 animals).
- **There is a cost at blank dots.** Where the person left a blank, coarse + exact scored 0.552 against 0.503 for local. Where they drew ink it scored 0.976 against 1.922.
- **Over the whole page the change is small,** because few dots qualify: 0.477 bits, against 0.478 for full coarse and 0.496 for local.

| Animal | Dots | Local | Full coarse | **Coarse + exact** |
|---|---:|---:|---:|---:|
| Bird | 6,631 | 1.351 | 0.833 | **0.799** |
| Cat | 7,620 | 1.311 | 0.834 | **0.797** |
| Dog | 8,004 | 1.378 | 0.832 | **0.792** |
| Frog | 8,255 | 1.234 | 0.815 | **0.779** |
| Horse | 5,988 | 1.134 | 0.804 | **0.788** |
| Elephant | 6,939 | 1.253 | 0.837 | **0.802** |
| Fish | 5,172 | 1.331 | 0.845 | **0.807** |
| Giraffe | 9,653 | 1.671 | 0.863 | **0.832** |
| Rabbit | 8,103 | 1.247 | 0.876 | **0.825** |
| Butterfly | 6,979 | 1.212 | 0.755 | **0.709** |

**Removing one exact match** cost 0.007 bits on average where others remained (48,289 dots). At the 25,055 dots with a single match, removing it switches off all the shared evidence, coarse included, and cost 0.437 bits. That second figure should not be credited to the exact pattern.

## Continuing a line

From 60,826 starting points in the human sketches, each method drew the next seven dots using its own output as it went.

| | Local | Full coarse | **Coarse + exact** |
|---|---:|---:|---:|
| Dots that differ from the person's | 38.0% | 36.7% | **36.3%** |
| The same, last six dots only | 36.8% | 36.3% | **36.1%** |
| All seven dots matched | 10.6% | 11.0% | **11.3%** |
| All seven matched, where the person drew ink | 4.0% | 5.6% | **5.8%** |
| Later dots that qualified | 16.7% | 16.5% | 16.6% |

Coarse + exact made fewer errors than each of the others for all ten animals, including over the last six dots (p = 0.002 each). **The gains are small and shrink quickly after the first dot.** These runs overlap, so this is descriptive.

## Drawing from blank paper

![First three attempts for every animal and method](drawings.png)

| Recognized | Local | Full coarse | Coarse + exact |
|---|---:|---:|---:|
| **Of 800** | **394 (49%)** | 376 (47%) | 370 (46%) |
| Judge named no animal | 96 | 122 | 111 |

| Coarse + exact against | Gained | Lost | Net | Animals better / worse / tied | Sign test, animals |
|---|---:|---:|---:|---:|---:|
| Local | 32 | 56 | −24 | 3 / 5 / 2 | 0.73 |
| Full coarse | 28 | 34 | −6 | 2 / 4 / 4 | 0.69 |

- **No evidence of better drawings, and a lean toward worse ones.** Most of the loss came from dog (19 to 10) and horse (40 to 31).
- The shared evidence was used at about 45 dots in each drawing. About 10 dots per drawing ended up different from local.
- No drawing was blank. Local scored 394 here and 404 in 146 because the random numbers are new.

## What this says about learning

- **The learner can use a small pattern somewhere it never saw it.** The original version could not, because it keeps separate counts for each position.
- **Better prediction again did not mean better drawing.** [146](../146-pictures/report.md) found the same with strokes from other animals.
- **One possible reason, not tested here:** ten nearby dots say how a line continues, but not which part of the animal is being drawn. While drawing, the model also has only its own earlier dots to go on.
- **This is not transfer of a part.** The pattern covers a patch at most six dots wide and three high. Nothing here shows that the model can move an ear, or knows what one is.

## Run

- Code `bde887963887cf7f888f80fe3b95ca5d5efce82c`. Python 3.12.3, NumPy 2.2.6, Pillow 13.0.0, CPU only, one thread.
- The 146 batch for eight examples was remade exactly, 404 of 800, before any new sketch was opened. Local predictions and drawings on the new inputs also matched the 146 code.
- All 66 tests and the smoke pass succeeded, with none skipped. One run, no retries.
- 28 seconds in total, 17 for the full study. Peak memory was 0.31 GB. Local output was under 1 MB.
- Seeds and rows were as requested. Digests are in the [summary](summary.json).

## For the next design

1. **Give the model a view of the whole drawing so far,** such as a rough, shrunken copy of the page. This was suggested after 146 and tests the possible reason above.
2. **Judge new methods on drawing as well as prediction.** Two studies in a row have shown them moving apart.
3. **Repeat with other sets of eight sketches.** This would show whether the drop for dog and horse is more than chance.

## Limits

One set of eight training sketches per animal, ten animals and one judge. Dots from the same sketch are not independent, so the main test counts animals. The full coarse control and the refinement were chosen after a small pilot on other sketches, before the test sketches were opened. The weight of four was fixed and not tuned. The judge misses 37% of real sketches and is weak on dogs. Only the first table was the primary test. No correction was made for multiple comparisons.

Sketches come from the [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) by Google, Inc., under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only generated drawings are shown.
