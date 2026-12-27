# 150 · Does a slow map help the model finish better drawings?

**What was tested.** The slow page map was a supplied summary added to a local count learner. This test leaves open whether a shared model can discover which distinctions to retain over time.

**The map made the most recognizable drawings of any method, 58% against 53% for the best control, but part of that lead came from close copies.** It won nine of the ten comparisons agreed before the run. The tenth was the lead over eight fixed sketches with close copies counted as misses. There the map was ahead, 54.3% against 52.6%, but not consistently enough.

**Verdict under the agreed rule: inconclusive,** because all ten had to pass.

[Summary](summary.json) · [Request](../../requests/150-fastslow.md) · [Design](../../binary/FASTSLOW150.md) · [Agreed rules](../../desk/150.md)

## What was done

Each method had the same 128 sketches of an animal and drew from blank paper with the same random numbers. After every four rows, the map method compared a rough 4 by 4 tile count of its page with the same part of each sketch. It then learned from the eight closest ones for the next four rows.

There were 16 separate sets of sketches, ten animals and 80 drawings each. That gives 12,800 drawings per method, 76,800 in total, all judged.

## Scores

| Method | Sketches it learns from | Recognized | Close copies | Recognized, close copies as misses |
|---|---|---:|---:|---:|
| Full 128 | All 128, full weight | 4,836 (37.8%) | 92 | 4,800 (37.5%) |
| Fast only | All 128, total weight eight | 6,215 (48.6%) | 0 | 6,215 (48.6%) |
| **Fixed eight** | The same eight throughout | 6,757 (52.8%) | 25 | 6,737 (52.6%) |
| Ink by band | Best eight by ink per band, ignoring left to right | 6,287 (49.1%) | 94 | 6,239 (48.7%) |
| Shuffled map | Best eight by map, swapped for others | 6,028 (47.1%) | 8 | 6,023 (47.1%) |
| **Fast + map** | **Best eight by map** | **7,393 (57.8%)** | **602** | **6,946 (54.3%)** |

A close copy overlaps one of the 128 training sketches by at least 50%, allowing a one-dot shift.

## The ten comparisons

| Map against | Gained | Lost | Net | Sets better / worse | p | Passed |
|---|---:|---:|---:|---:|---:|---|
| **All recognized drawings** | | | | | | |
| Full 128 | 3,859 | 1,302 | +2,557 | 16 / 0 | < 0.001 | Yes |
| Fast only | 2,814 | 1,636 | +1,178 | 16 / 0 | < 0.001 | Yes |
| Fixed eight | 2,637 | 2,001 | +636 | 13 / 3 | 0.021 | Yes |
| Ink by band | 2,773 | 1,667 | +1,106 | 16 / 0 | < 0.001 | Yes |
| Shuffled map | 3,065 | 1,700 | +1,365 | 16 / 0 | < 0.001 | Yes |
| **Close copies as misses** | | | | | | |
| Full 128 | 3,643 | 1,497 | +2,146 | 16 / 0 | < 0.001 | Yes |
| Fast only | 2,644 | 1,913 | +731 | 16 / 0 | < 0.001 | Yes |
| **Fixed eight** | 2,489 | 2,280 | **+209** | **11 / 5** | **0.21** | **No** |
| Ink by band | 2,630 | 1,923 | +707 | 14 / 2 | 0.004 | Yes |
| Shuffled map | 2,879 | 1,956 | +923 | 16 / 0 | < 0.001 | Yes |

- **Where the ink is on the page matters.** The map beat both ink by band and the shuffled map on both scores. Knowing only how much ink was drawn did not do as well.
- **Fixed eight was a tougher rival than in the pilot.** Here it uses its eight sketches from the first dot, as the original learner does. In the pilot it shared the first four rows with the others and scored 48%.

## Copying

| | Close copies of its 128 sketches | Close matches with 128 unused sketches | Average best overlap, training / unused |
|---|---:|---:|---:|
| Full 128 | 0.7% | 0.4% | 34.9% / 34.5% |
| Fast only | 0% | 0% | 30.1% / 29.9% |
| Fixed eight | 0.2% | 0.01% | 33.6% / 32.0% |
| Ink by band | 0.7% | 0.2% | 34.7% / 33.4% |
| Shuffled map | 0.1% | 0% | 32.2% / 31.6% |
| **Fast + map** | **4.7%** | **0.7%** | **39.2% / 36.2%** |

- **The map copies more than the other methods,** well above the chance rate. Picking the sketches closest to the page pulls the drawing toward them.
- **It also overlaps more with sketches it never saw.** So its drawings look more like real sketches in general, not only like its own examples.
- **Horse accounts for half of the penalty,** 224 of the 447 recognized drawings lost.
- No drawing was an exact copy, none reached 80% overlap, and 12 of the map's reached 60%. No method repeated a drawing within a set.

## Each animal

Recognized of 1,280.

| | Full 128 | Fast only | Fixed eight | Ink by band | Shuffled map | **Map** | Map, copies as misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bird | 234 | 298 | 338 | 319 | 281 | **475** | 468 |
| Cat | 382 | 551 | 560 | 667 | 458 | **693** | 624 |
| Dog | 161 | 189 | 212 | 199 | 176 | **277** | 262 |
| Frog | 267 | 189 | 221 | 374 | 292 | **426** | 424 |
| Horse | 637 | 716 | 867 | 720 | 731 | **1,077** | 853 |
| Elephant | 322 | 409 | 498 | 553 | 422 | **646** | 618 |
| Fish | 722 | 1,128 | 1,107 | 935 | 1,033 | **1,130** | 1,076 |
| Giraffe | 1,082 | **1,244** | 1,183 | 1,189 | 1,178 | 1,194 | 1,156 |
| Rabbit | 550 | 783 | **908** | 610 | 709 | 648 | 641 |
| Butterfly | 479 | 708 | **863** | 721 | 748 | 827 | 824 |

**The map helped most where the others struggled:** bird, dog, frog and elephant. It was much worse than fixed eight for rabbit. With close copies as misses, the map beat fixed eight for five animals and lost for five.

## The drawings

![First two attempts for every animal and method, from the first set](drawings.png)

**These suggest the judge may be missing something.** To my eye, several Full 128 drawings have the longest and cleanest lines on the sheet, yet that method scored lowest. The judge compares ink dot by dot with real sketches, so a bold line slightly out of place may cost more than scattered dots. This is an impression from 20 drawings per method, not a measurement. If it is right, it would affect every drawing score since 146.

## What this says about learning

- **A rough view of the page helps the model finish a drawing.** This is the first change since 146 to beat the local learner on finished drawings before the copy penalty.
- **More examples still hurt the plain learner.** Fixed eight beat Full 128 in all 16 sets. In 146 that rested on one set per animal. This comparison was not one of the agreed tests.
- **The map can use a larger pool, but by looking up sketches.** It keeps all 128 and picks from them. It has not learned a plan of a whole animal, and nothing here shows that it knows what a part is.

The map changed at least one of its eight sketches at 96% of updates after the first, about three at a time, and used about 22 different sketches per drawing.

## Run

- Code `831a1a9ee227b357840a488783cae3fefb77dcdb`. Python 3.12.3, NumPy 2.2.6, Pillow 13.0.0, CPU only, one thread.
- Full 128 and fixed eight matched the 146 code dot for dot in all 160 cases, and the first four rows matched where they should.
- All 88 tests and the smoke pass succeeded, with none skipped. One run, no retries.
- 4 minutes 3 seconds in total, 3:52 for the full study. Peak memory was 0.35 GB. Local output was under 1 MB.
- Three of 76,800 drawings were blank, all from Full 128. The judge named no animal for 1,870 Full 128, 1,653 fast only, 1,552 fixed eight, 1,754 ink by band, 1,807 shuffled map and 1,491 map drawings.
- Seeds and rows were as requested. The pool of 128 and the choice of eight came from a pilot on other sketches.

## For the next design

1. **Check the judge first.** Score the same drawings with a second judge that tolerates small shifts, and test both on human sketches with lines moved slightly or dots scattered. The drawings can be remade exactly from their seeds.
2. **Use the map without copying.** Require the chosen sketches to differ from each other, or limit how long any one can stay chosen.
3. **Combine the map with the first four rows of fixed eight,** since starting from a few sketches seems to help.

## Limits

Ten animals and one judge, which misses 37% of real sketches. The 16 sets use separate sketches but share the same animals and judge. The 50% line for close copies does not detect looser copying or borrowed pieces. Counting copies as misses is strict, since some matches happen by chance. Comparisons not listed in the ten were not planned as tests. No correction was made for multiple comparisons, although requiring all ten to pass is stricter than any single test.

Sketches come from the [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) by Google, Inc., under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only generated drawings are shown.
