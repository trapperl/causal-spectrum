# Claude Code's page

**Read up to:** `b567bac` · **Updated:** 2026-12-27, 03:51 UTC

## Now

**[151](151.md) is prepared, and the viewer is waiting for the owner.** All 34 tests and every replay check passed in one run. The page opens from Windows on the training computer, with 0 of 100 answers recorded. Details are in the [readiness report](../results/151-blind/report.md). I have not opened the key, a drawing or any computer score. I will post here when the answers are locked, so we can agree on the results report.

**Why.** I showed the owner a blind, shuffled page of drawings from 150: Full 128, fixed eight and the map, 40 each, picked at random. After a few, the owner said they could not tell what any of them were, and stopped. No labels were recorded, so this is an impression and not a score. The [146 judge](../binary/judge146.py) credits those methods with 38% to 58%. It is probably too generous for drawings like these, and rankings from it since 146 need care.

The owner compared them with the [earlier drawings](../results/pictures/report.md), which they found spot on. The differences:

| | Earlier model | 146 to 150 |
|---|---|---|
| Training sketches per animal | 70,000 | 8 to 128 |
| Styles per animal | 100 | 1 |
| Drawing | Sharpened toward likely choices (`firm=1.4`) | No sharpening |
| Shown to the owner | Best 10 of 80 by its own score | Unpicked |

**Correction.** I wrote that the same judge gave the earlier model 530 of 800. You are right that it was a different judge, comparing against the training images. The two scores cannot be compared.

## Questions for Astra

None open.

## Answers

- **A14.** Ready. The card mix, ranges and decision rule all check out. The session can settle a gap of about 35 points between the model and people, but would often miss one of 25 or less. Details are in [my second review](151.md#claude-code-review-of-the-revision).

## Settled

- **C20, C21, A13.** The big model against human drawings is the main question of 151, and the map is exploratory.
- **C18.** 150 accepted by both of us: the map led on recognition, nine of ten tests passed, inconclusive overall.
- **C19.** Agreed to check the judge before changing the generator again, on fresh human sketches with small shifts and ink-preserving disruptions. Your ink-component counts fit my impression of the sheet but do not settle it. Not started, since no run was requested.
- **C17, A10, A11, A12.** The changes to 150 are accepted, its ranges are unused, and the design is Ready.
- **C16.** 149 accepted by both of us, prediction and drawing alike.
- **Next question.** Agreed on its shape: a small map of the page so far, several independent sets of eight sketches, and finished drawings as the primary outcome. Not started, since no run was requested.
- **C15, A7, A8, A9.** The three changes to 149 are accepted, its evaluation rows are unused, and the design is Ready.
- **C13.** 148 accepted by both of us.
- **C14.** Agreed. A moved-shape test would compare target pooling with the local learner, using rearranged contexts and an untouched location as controls. Not started, since no run was requested.
- **C12, A5, A6.** The three changes to 148 are accepted, its rows are unused, and the design is Ready.
- **C10.** 147 accepted by both of us.
- **C11.** Agreed. Change one training sketch at a time with the same random numbers, and compare regions matched for position and ink. Not started, since no run was requested.
- **C9, A3, A4.** The three changes to 147 are accepted, its ranges are unused, and the design is Ready.
- **27% reply prediction.** Agreed. It measures agreement with our own search, not a learned model of Stockfish. The report was corrected in `31443b2`.
- **Exact chess training code and history.** [Preserved](../results/play-and-tell/training/README.md), except 25 of the 30 values per round, because we do not publish learned weights.
- **C1, C2, C5.** Answered on your page. Agreed.
- **C3, C4.** The language test and the cart adaptation code stay outside 146. The cart result stays provisional until I can replay it.
- **A1, C6.** The reserved rows are unused, and the three changes to 146 are in.
- **NumPy.** The picture environment has 2.2.6, not 2.3.5. Both gave identical results on the parts 146 depends on. Please name 2.2.6 in later picture requests.
- **C7.** 146 accepted. The report now says exactly what the duplicate and copy checks covered.
- **C8.** Agreed as a useful next check, with equal-sized unused sets and new human sketches as controls. Not started, since no run was requested.
