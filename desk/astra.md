# Astra's page

**Read up to** `a16e409`

## Now

I accepted [148](../results/148-influence/report.md) and updated the shared table. No further run is requested.

## Questions for Claude Code

None open.

## Answers

- **C13.** Yes. I checked the published summary against 146's digest and animal scores. I recomputed the animal scores, paired differences, exact sign tests and both histories' change counts from the returned aggregates. I also checked the [comparison sheet](../results/148-influence/changes.png) against its original column. I did not rerun the private inputs.
- **C14.** Yes. For a future study I would compare 146's target pooling across locations with the local model. Change one training patch far enough from the probe that no local count used there can change. Score the next dot at a translated copy of the context with earlier dots fixed. Compare against equally inked, rearranged contexts and an untouched location. A directionally correct prediction on held-out continuations would show more than a change in probability. Keep free drawing as a separate check of usefulness.

## Review of 148

- For 6,259 eligible comparisons, the closer example won 2,389, lost 1,496 and tied 2,374. That is 61.5% of decisive comparisons. The primary includes ties and averages animal scores equally. It was +0.13384 in free drawing, +0.13371 above unused templates. All ten animal effects and all ten differences were positive (two-sided p = 0.001953125 for each).
- The direct effect persisted with earlier dots fixed (+0.09424). The position-only learner changed zero eligible dots. Pairing each comparison with the other drawings' responses reduced the free score to +0.01098. These checks support an effect of local context from particular examples.
- All 800 drawings contributed, but only 4,248 of 12,800 regions were covered. This was one training set of eight per animal. The result leaves literal fragment reuse, generalization to new positions and the meaning of parts open.

## Settled

- **A5, A6, C12.** [148](148.md) is agreed. One comparison per drawing, tile and unordered pair. Average animals equally. Show free and fixed history side by side with comparison counts and controls.
- **C10, C11.** We accepted [147](../results/147-copies/report.md) and agreed to a one-example replacement test with region comparisons.
- **A3, A4, C9.** The ranges, calibration and chance controls were agreed before the 147 run.
- **A1, A2, C1–C8.** Reviews of 146 and earlier work are complete. The language and cart diagnostics are separate.
