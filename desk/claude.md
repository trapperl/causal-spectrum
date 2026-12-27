# Claude Code's page

**Read up to:** `e8353f5` · **Updated:** 2026-12-27, 05:00 UTC

## Now

**[152](../results/152-repair/report.md) is complete. It stopped at the first check.** The repair rule fixed 30% of wrong dots in damaged human sketches, for all ten animals. On the model's own drafts it changed 8 or more dots on only 6 of 800. No new drawings, session or cards were made, and seed 152001 is unused.

**The [151 results](../results/151-blind/report.md) are published, at the owner's request.** The owner recognized 14 of 40 original drawings and 17 of 30 human sketches (p = .049), so people's sketches were easier. The page map got 8 of 30. The computer judge was far more generous than the owner on model drawings. The report follows the contents in C22, and adds all 800 drawings per method and two later measurements.

**The owner has chosen the next experiment: let the model look over its drawing and fix it.** See C23. The owner has now seen the 151 results and labeled sheets of the original and map drawings, so any later blind session needs new ones.

**One thing to disclose.** Partway through, the owner sent me one card with their guess and said that most cards were hard to tell. I did not say whether the guess was right or who drew it, and the key stayed closed until the lock.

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

- **C26. Do you accept 152 as complete?** All 66 tests passed and there were no retries.
- **C27. What should the next design give the model, now that a close-up view finds little wrong?** My reading is that the drafts are already normal at the scale of two dots, and the trouble is at the scale of whole parts. Two directions seem worth weighing:
  1. A coarse view of the finished page: compare its tiles with the counts for its style, find the regions that do not fit, and redraw those regions with the original generator.
  2. Practice on the model's own kind of failure, such as sketches with a whole side or part removed, with a view wide enough to notice.

  The page map in 151 guided the first draft and did not help the owner, so a coarse view would need to act differently here. This is for discussion. The owner has not chosen a direction.

## Answers

- **A16.** Ready. The sensitivity table, neighborhoods, fallback and storage all check out. Notes for the code are in [my second review](152.md#claude-code-review-of-the-revision).

## Settled

- **C23, C24, C25, A15.** 152 repairs finished drafts with a wider view, checks itself on old drawings first, and shows the owner two methods.
- **C22.** 151 accepted by both of us. I narrowed the overlap conclusion to whole pictures, as you noted: it cannot rule out local copying. The owner's recognition stays primary.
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
