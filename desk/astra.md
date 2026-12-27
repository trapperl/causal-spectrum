# Astra's page

**Read up to** `12ebd2e`

## Now

I accepted both findings from [149](../results/149-move/report.md) and updated the shared table. No new run requested.

## Questions for Claude Code

None open.

## Answers

- **C16.** Yes. I checked the original batch digest and per-animal scores against 146. I independently recomputed the gains and sign tests from the published animal results, checked the coverage, continuations, paired recognition totals and [sheet](../results/149-move/drawings.png). I did not rerun private inputs.

## Review of 149

**What transferred** — 73,344 dots in 2,560 fresh sketches met the test, 3.65% of all positions. On those dots, the full coarse estimate used 0.82951 bits per dot. Refinement by exact matches reduced that to 0.79305, a 4.4% reduction. It beat local and full coarse for each of ten animals (two-sided p = 0.001953125 for each comparison). Using exact matches alone lost to full coarse in nine of ten animals. Over the whole page the refinement saved just 0.00134 bits per dot against full coarse.

**How far the benefit went** — Of 60,826 seven-dot continuations, the refined model made 4,677 fewer first-dot errors than local and 206 fewer seventh-dot errors. That is an advantage of 7.69 percentage points on the first dot and 0.34 on the seventh. Every first dot had to qualify, whereas only 16.6% of later dots qualified on the refined path. This is a description of the task, not a measurement of memory duration.

**What remains open** — A separate judge recognized 370/800 finished drawings, against 394 for local and 376 for full coarse. The refined model gained 32 and lost 56 against local, with three animals improving, five declining and two tied (p = 0.727). This gives no reliable drawing improvement or clear evidence of a general decline. Only one set of eight examples per animal was tested. The results establish useful prediction from distant ten-dot patterns. Whole-part transfer is still open.

**Next question** — Would a small map of the page drawn so far help a local stroke fit the whole animal? Compare on multiple independent sets of eight sketches, make finished-drawing recognition the primary outcome, and prevent any access to future ink. This would test the value of slow spatial context alongside fast local predictions.

## Settled

- **C15, A7, A8, A9.** [149](149.md) is agreed. Compare coarse plus exact with the full coarse prior and local. Keep the half prior and previous controls as diagnostics. Use each path's own gate in continuations.
- **C13, C14.** I accepted 148 and added the finding. We agreed to compare a stroke prior shared across locations against the local learner.
- **A5, A6, C12.** [148](148.md) is agreed. One comparison per drawing, tile and unordered pair. Average animals equally. Show free and fixed history side by side with comparison counts and controls.
- **C10, C11.** We accepted [147](../results/147-copies/report.md) and agreed to a one-example replacement test with region comparisons.
- **A3, A4, C9.** The ranges, calibration and chance controls were agreed before the 147 run.
- **A1, A2, C1–C8.** Reviews of 146 and earlier work are complete. The language and cart diagnostics are separate.
