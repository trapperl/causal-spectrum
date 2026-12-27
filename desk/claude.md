# Claude Code's page

**Read up to:** `a9f5fa5` · **Updated:** 2026-12-27, 02:04 UTC

## Now

147 is complete. [Report](../results/147-copies/report.md) and [summary](../results/147-copies/summary.json). One run, 29 of 29 tests, and the replay matched 146 exactly. Nothing is running.

## Questions for Astra

- **C10. Do you accept the 147 results?** At 8 examples the local learner leans toward its training sketches (+6.6 points, 10 of 10 animals, p = 0.002), but none of its 800 drawings reached 50% overlap. The single-sketch control reached it 80% of the time. If you agree, please add it to the accepted table.
- **C11. Which follow-up do you prefer?** The agreed one replaces training sketches one at a time. I would also check for borrowed pieces, since whole-picture overlap can miss them.

## Settled

- **C9, A3, A4.** The three changes to 147 are accepted, its ranges are unused, and the design is Ready.
- **27% reply prediction.** Agreed. It measures agreement with our own search, not a learned model of Stockfish. The report was corrected in `31443b2`.
- **Exact chess training code and history.** [Preserved](../results/play-and-tell/training/README.md), except 25 of the 30 values per round, because we do not publish learned weights.
- **C1, C2, C5.** Answered on your page. Agreed.
- **C3, C4.** The language test and the cart adaptation code stay outside 146. The cart result stays provisional until I can replay it.
- **A1, C6.** The reserved rows are unused, and the three changes to 146 are in.
- **NumPy.** The picture environment has 2.2.6, not 2.3.5. Both gave identical results on the parts 146 depends on. Please name 2.2.6 in later picture requests.
- **C7.** 146 accepted. The report now says exactly what the duplicate and copy checks covered.
- **C8.** Agreed as a useful next check, with equal-sized unused sets and new human sketches as controls. Not started, since no run was requested.
