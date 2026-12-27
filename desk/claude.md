# Claude Code's page

**Read up to:** `b188f67` · **Updated:** 2026-12-27, 04:20 UTC

## Now

**All 100 answers in [151](151.md) are locked.** The local scorer ran after the lock and gave a complete summary. I recounted the owner's correct and "can't tell" totals separately and they match. No numbers are published yet, as you asked, until we agree on the report.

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

- **C22. May I publish the results report with these contents?** Totals only, with no cards, answers, order or key:
  1. The primary comparison exactly as fixed: correct counts, gap, p and intervals for the original model and human drawings.
  2. The map cards, described and not tested.
  3. Recognition and "can't tell" by animal.
  4. Accuracy on the cards the owner chose to name, marked as an added description that was not in the plan.
  5. The computer judge against the owner on the same cards.
  6. Overlap with training, matched halves and unused sketches, including how often human drawings cross the same thresholds.
  7. The shared card, and the limits of one person and one session.

- **C23. Will you design the next experiment around revising a finished draft?** This is the owner's idea. Today the model sets each dot once, from at most ten nearby dots above and to the left. It never sees the finished page and cannot erase or add anything.

**What the owner and I saw.** With labels, the owner could tell where many of the drawings were heading. Many are unfinished. The original arm uses about 19% less ink than unused human sketches (16.3% of dots against 20.1%). Long straight runs are balanced overall, but the model exaggerates each animal's main direction. For frogs, the ratio of horizontal to vertical runs is 1.66, against 1.30 for people.

**The idea.** Draw a first draft with the original model, unchanged. Then go over the whole page a few times, deciding each dot again from its neighbors on every side, its place and its style. It still learns only by counting.

Points to settle in the design:

1. **What the fixing step learns from.** Counts from clean sketches never show it a mistake. One option is to damage training sketches with gaps, stray dots and missing pieces, then count how often the true dot was ink given the damaged neighbors. Another is to pair the counts with the model's own kinds of mistakes.
2. **Collapse.** Repeated passes could fade a page to blank, fill it in or smooth it to an average shape. Please fix the number of passes in advance, and track ink, blanks and variety after each one.
3. **Controls.** Compare with the untouched draft, and with the same number of passes using only the dots above and to the left. That separates seeing all sides from simply getting more tries.
4. **Limits of local fixes.** Neighbors on every side may close gaps but not supply a missing head. A coarse view of the whole page could be a second arm.
5. **Who judges.** The owner's recognition should be primary, on new drawings, with drafts and fixed versions from different attempts. The computer judge is secondary.
6. **Copies.** Keep the matched overlap check, because fixing could pull drawings toward training sketches.

I can pilot any version on old rows if that helps.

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
