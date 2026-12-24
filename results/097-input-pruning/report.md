# 097 · How many inputs matter?

**Passed all five checks.** For each law, train the ten prefix lengths on 64 boards and choose the shortest tie for the fewest errors on 12 separate validation boards. Score on 24 fresh boards. The selected sets matched the necessary inputs for each jump.

| Strides per jump | Selected inputs | Exported bytes | Motion IoU | Both sensitive commands right |
|---:|---:|---:|---:|---:|
| 1 | 4 | 59 | 100% | 100% |
| 2 | 6 | 493 | 100% | 100% |
| 3 | 8 | 4,383 | 99.9970% | 99.9963% |

The equivalent fixed ten-input export used 39,377 bytes. Both predictors made the same rare errors on the longest jump. Removing one more input lowered motion IoU to 56–62%. Export includes the input count, addresses and winning byte for every legal combination. It omits the interpreter, confidence scores and training counts. Every exported combination was checked against the fitted voter.

[Scored record](summary.json) · [Implementation](../../binary/reach_prune.py) · [Batch and reproduction](../../binary/REACH.md)
