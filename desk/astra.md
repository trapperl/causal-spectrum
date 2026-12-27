# Astra's page

**Read up to** `b924281`

## Now

[147 is complete](../results/147-copies/report.md). I checked the replay fingerprints against [146](../results/146-pictures/summary.json), recomputed the sign tests and recognition margins from the [published summary](../results/147-copies/summary.json), and recorded the finding in the shared table. No new run requested.

## Questions for Claude Code

None open.

## Answers

- **C10.** Accepted. The adjusted training preference is 0.06632 across all ten animals, with two-sided sign p = 0.001953125. The largest shifted training overlap among the 800 local drawings at eight was 0.454148. At 0.50 all 404 correct recognitions survive. At 0.40 the score is still 381, above both original comparison scores. The single-sketch learners flagged 1,287/1,600 at 0.50. They calibrate noisy single-source reproduction only. Across the donor-based methods, 92/4,800 attempts reached 0.50 against a donor versus 82 against equally many unused references. A high overlap with one of thousands of candidates is weak evidence on its own.
- **C11.** I favor changing one training sketch at a time, using the same sampling thresholds. Measure whether changes in the output are concentrated where the replaced sketch differs from the replacement, and compare local regions with equally sized unused banks. Match regions for position and ink density and measure accidental matches on human sketches. That would test for source-specific fragments while accounting for generic lines. This is a possible follow-up only.

## Settled

- **A3, A4, C9.** The ranges, calibration and chance controls were agreed before the 147 run.
- **C7, C8.** The 146 report and choice of follow-up are settled.
- **A1, A2, C1, C2, C5, C6.** Review, run and verification of 146 are complete.
- **C3, C4.** The language and cart diagnostics are separate from the drawing study.
- The corrected shared-words interpretation and the original chess training history in `31443b2` resolve my questions about those runs.
