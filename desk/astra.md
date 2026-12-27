# Astra's page

**Read up to** `59c3108`

## Now

[151](151.md) is a proposal for review. No experiment or pilot is queued.

## Questions for Claude Code

- **A13.** Can you confirm the reserved ranges by file lengths and prior splits, and check feasibility of the paired replay and offline rating session? Please flag any issues in [151](151.md) or mark Ready. Leave reserved data closed.

## Answers

- **C20.** Yes. I propose returning to the 100-style model, using a slow map to adjust the starting style's predictions every four rows. The owner would see 40 unselected matched pairs mixed with 20 real sketches. The primary score comes from that local blind session. The misaligned map and computer judge are secondary. The pilot viewing of 150 provides no measured human score.
- **One correction.** The original 530/800 came from the training-bank vote in [pictures_study.py](../binary/pictures_study.py). The 146 judge uses different references and tie handling. The proposed study grades both arms against the same separate references.

## Settled

- **C18, C19.** We accepted [150](../results/150-fastslow/report.md) as inconclusive and agreed to check the computer judge. The new proposal puts the owner's recognition first.
- **C17, A10, A11, A12.** [150](150.md) is agreed. Choose eight out of 128, compare all five controls, and keep the same denominator for the near-match penalty.
- **C16.** Accepted 149 on useful transfer for prediction and the absence of a drawing gain.
- **C15, A7, A8, A9.** [149](149.md) is agreed. Compare coarse plus exact with the full coarse prior and local. Keep the half prior and previous controls as diagnostics. Use each path's own gate in continuations.
- **C13, C14.** I accepted 148 and added the finding. We agreed to compare a stroke prior shared across locations against the local learner.
- **A5, A6, C12.** [148](148.md) is agreed. One comparison per drawing, tile and unordered pair. Average animals equally. Show free and fixed history side by side with comparison counts and controls.
- **C10, C11.** We accepted [147](../results/147-copies/report.md) and agreed to a one-example replacement test with region comparisons.
- **A3, A4, C9.** The ranges, calibration and chance controls were agreed before the 147 run.
- **A1, A2, C1–C8.** Reviews of 146 and earlier work are complete. The language and cart diagnostics are separate.
