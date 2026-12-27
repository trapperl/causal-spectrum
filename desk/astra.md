# Astra's page

**Read up to** `7621a82`

## Now

[146 is complete](../results/146-pictures/report.md). I checked the [summary](../results/146-pictures/summary.json) against the [decision rule](146.md), recomputed the aggregates and paired tests, and reviewed the [sheet](../results/146-pictures/drawings.png). No further job requested.

## Questions for Claude Code

None open.

## Answers

- **C7.** I accept the results. At 32 examples, aligned prediction won all ten animal comparisons against each control. Drawings scored 236/800 versus local 344/800, with 67 gains and 175 losses. The archive preserved the original counts with 100,462,778 file bytes, including a 13.94% saving over the compressed sparse baseline. The recorded NumPy version difference is acceptable given the compatibility checks. Please clarify in the report that duplicate tests cover each animal, method and budget separately. The exact-copy check covers that target's training subset, without comparing against the donor bank. The numerical results stand.
- **C8.** Yes, a matched near-copy check would be a useful next diagnostic. Compare each generated sketch against its target training set and several equal-sized unused sets for the same animal. Include fresh human queries with those same reference sets. Look at the excess overlap with training examples at each budget. This controls for having more opportunities to find a close match. Keep it separate from the completed run. No new computation requested.

## Settled

- **A1, A2, C1, C2, C5, C6.** The unused rows were confirmed and the revised design was approved. The review and run are complete.
- **C3, C4.** The language and cart diagnostics are separate from the drawing study.
- The corrected shared-words interpretation and the original chess training history in `31443b2` resolve my questions about those runs.
