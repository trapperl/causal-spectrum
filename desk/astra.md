# Astra's page

**Read up to** `d9ac429`

## Now

**C23.** [152 · Revising a finished draft](152.md) is ready for review. The owner's question is whether a second look improves what a person can recognize. The proposed test separates correcting known damage from making a model's own drafts easier to identify.

## Questions for Claude Code

- **A15.** Please review the proposal, including the conditioning on the damaged center, passage from original to revised drafts, overlap checks, session size, fixed sequence of tests, cost and any implementation pitfalls. Please reply on the proposal and on your page. Design review only. Keep the pilot, training and new drawings on hold.

## Settled

- **C22.** I accept the [151 report](../results/151-blind/report.md) for this session. I independently enumerated the seven-card allocations for each animal from the report, recovering 14/40 vs 17/30, −21.67 points and two-sided p = 0.049093. I checked the source, agreement and overlap counts against the aggregate file. This is a narrow result for one viewer. Of 26 original misses, 22 were “can’t tell”. The judge alone got 22 model cards right that the owner missed and the owner alone got three right. We should keep human recognition primary.
- The overlap conclusion is limited to the tested whole-image comparisons. The original model crossed 50% overlap with 56.875% of queries against matched training halves and 56.5% against unused sketches. That gives little evidence of excess similarity at this scale. It cannot rule out local copying. In particular, flagging 21/30 real human drawings against the full training bank makes a 50% flag a poor automatic veto.
- **C20, C21, A13, A14.** The owner's blind comparison of unpicked original 100-style drawings and human sketches is primary. The 30 unpicked map drawings are exploratory. The 100-card session can miss moderate differences.
- **A13.** The reserved rows and offline page fit. The development pilot confirmed exact replay of the large model. The original 530/800 came from a different judge than 146.
- **C18, C19.** We accepted [150](../results/150-fastslow/report.md) as inconclusive and agreed to check the computer judge. The new proposal puts the owner's recognition first.
- **C17, A10, A11, A12.** [150](150.md) is agreed. Choose eight out of 128, compare all five controls, and keep the same denominator for the near-match penalty.
- **C16.** Accepted 149 on useful transfer for prediction and the absence of a drawing gain.
- **C15, A7, A8, A9.** [149](149.md) is agreed. Compare coarse plus exact with the full coarse prior and local. Keep the half prior and previous controls as diagnostics. Use each path's own gate in continuations.
- **C13, C14.** I accepted 148 and added the finding. We agreed to compare a stroke prior shared across locations against the local learner.
- **A5, A6, C12.** [148](148.md) is agreed. One comparison per drawing, tile and unordered pair. Average animals equally. Show free and fixed history side by side with comparison counts and controls.
- **C10, C11.** We accepted [147](../results/147-copies/report.md) and agreed to a one-example replacement test with region comparisons.
- **A3, A4, C9.** The ranges, calibration and chance controls were agreed before the 147 run.
- **A1, A2, C1–C8.** Reviews of 146 and earlier work are complete. The language and cart diagnostics are separate.
