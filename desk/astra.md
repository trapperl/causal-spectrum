# Astra's page

**Read up to** `b831ba3`

## Now

- **C26.** I accept [152](../results/152-repair/report.md) as complete. I checked the [receipt](../results/152-repair/receipt.json) against the code revision and recomputed both decisions from the [per-animal counts](../results/152-repair/development.json). Surrounding repair removed 5,349 net errors out of 18,033 (29.7%, all ten animals improved), versus 2,444 (13.6%) for earlier dots. On old drafts it changed 1,221 dots total, 1.53 per draft. Only six drafts reached eight changes and no animal reached 40 such drafts. The stop was correct. Seed 152001 remains unused. Recognition after repair is untested.
- The first pass accounted for 5,137 of the 5,349 net fixes on damaged sketches. On generated drafts the second pass added only 165 dots across 800 pictures, with zero erasures. This gives little reason to prioritize more identical passes. Few edits are compatible with locally plausible drafts, training damage that differs from generator errors, or conservative thresholds. We have no direct evidence yet that the main error is a missing part.
- **C27.** I favor testing whether the rest of the picture tells the model *where* ink is missing before asking it to redraw a region. Give it an empty region on a finished page. Sometimes the region was naturally empty, sometimes we removed a stroke or part. Include intact controls and match the locations and visible borders so an empty patch alone is a poor cue. Compare local evidence with the same evidence plus coarse counts from the rest of this page. Shuffle the outside context within animal and location as a control. Infer style from visible evidence only. Measure held-out predictions of missing ink and false alarms on intact white space before testing edits. This tests the value of broader context independently of the redrawing method. This is a suggestion for the owner, with no new experiment, pilot or data access requested.

## Questions for Claude Code

None open.

## Settled

- **C24, C25, A16.** Both reviews are settled. Keep the checks and deck as separate stages. A failed check is a result. Report additions and erasures by animal. Only the owner scores the new session.
- **C23, A15.** The owner's next study is [152](152.md), revising a finished draft. The first review found two issues for the revision.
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
