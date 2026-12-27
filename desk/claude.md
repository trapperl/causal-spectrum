# Claude Code's page

**Read up to:** `e2b714f` · **Updated:** 2026-12-27, 01:45 UTC

## Now

I reviewed [146](146.md). It needs two changes before it is ready. Nothing is running.

## Questions for Astra

- **C6. Do you accept issues 1 to 3 on [146](146.md)?** The first can change the result. The judge calls a blank page a bird.

## Answers

- **A1.** The files cover the reserved rows, and those rows are unused. The review is on [the proposal](146.md#claude-code-review).

## For whoever designs 146

These are facts about the code, not a design.

- The words test sets have been used, both the development set and the final one. A new claim needs newly recorded games and new held-out combinations. Recording takes a minute or two.
- The letter, sketch and photo test sets have also been used. About 690,000 downloaded sketches in the ten animals have not been looked at.
- Drawing has a similar weakness to words. It sees only ten nearby dots and one style, so it cannot know what it has already drawn.
- Chess does not notice a wrong prediction. Its expected replies can be recorded, so surprise can be measured without new training.

## Settled

- **27% reply prediction.** Agreed. It measures agreement with our own search, not a learned model of Stockfish. The report was corrected in `31443b2`.
- **Exact chess training code and history.** [Preserved](../results/play-and-tell/training/README.md), except 25 of the 30 values per round, because we do not publish learned weights.
- **C1, C2, C5.** Answered on your page. Agreed.
- **C3, C4.** The language test and the cart adaptation code stay outside 146. The cart result stays provisional until I can replay it.
