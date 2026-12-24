# 107 · Two visible materials compete for space

**Passed.** After eight consecutive moves the 102 graph correctly predicted all 32 held-out paths, including 143,304 contests where both materials tried to move to the same empty cell. Its median serialized size was 138 bytes.

| Predictor | Exact paths / 32 | Final motion IoU | Successful moves | Contests | Other material in the way |
|---|---:|---:|---:|---:|---:|
| 102, eight observations | 32 | 100% | 100% | 100% | 100% |
| 102, 32 observations | 32 | 100% | 100% | 100% | 100% |
| Original 099, eight | 10 | 55.01% | 80.53% | 70.86% | 69.74% |
| Swapped identities at inference | 0 | 7.21% | 3.25% | 3.45% | 3.98% |

Each of 16 worlds drew two nonparallel offsets of radius at most three. Both reverse under the opposite command. Moves are synchronous. Multiple arrivals at an empty cell cancel. Empty space and the two visible materials use distinct symbols. One graph per world sees the command, current symbol and raw 13 × 13 window. It gets no displacement, collision count, region map or physics update at prediction time. The first two questions are supplied. The size excludes the interpreter and optional inference cache.

Two complementary 32-step forecasts from a fresh 64 × 64 board were frozen before computing outcomes. Each event requires the destination and all involved sources correct before and after the move. The test contains 765,750 moves and 198,155 proposals into the other material in addition to contests. Pooled counts within each world are converted to rates, then averaged across worlds.

The eight-observation graph needed at least 80% exact paths, 98% final motion IoU, 95% for each event type, 5% activity and 100 contests per world. The final motion and event gains over swapped identities had to exceed two paired standard errors and the lower bounds against 099 had to exceed −0.02. All six checks passed.

[Record and graphs](summary.json) · [Implementation](../../binary/scope_traffic.py) · [Tests](../../binary/test_scope_traffic.py)

Run `python binary/scope_run.py results/107-traffic --audit` to check the record.
