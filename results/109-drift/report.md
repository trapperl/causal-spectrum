# 109 · What if the hidden physics moves?

**Passed.** Eight observations identified the drift speed in 24 of 24 worlds and recovered every row and command link. All 48 forecasts stayed exactly right for 64 steps. Treating the last inferred map as permanent failed in every path.

| Map extrapolation | Exact paths | Boundary motion IoU | Interior motion IoU | Exact crossings | Final motion IoU |
|---|---:|---:|---:|---:|---:|
| Learned speed | 48/48 | 100% | 100% | 100% | 100% |
| Frozen last map | 0/48 | 16.76% | 16.51% | 13.06% | 15.74% |
| Reverse inferred speed | 0/48 | 17.23% | 16.85% | 14.29% | 16.58% |
| True field diagnostic | 48/48 | 100% | 100% | 100% | 100% |

The model watches eight consecutive moves on a 64 × 64 board. A new scene starts as the same field of twelve hidden bands continues to move. Two complementary 64-step paths are locked before scoring. The model fits a single 102 graph using observed cell state, command and the states at inferred incoming and outgoing locations. The alignment step compares departures and arrivals over candidate integer velocities from −4 through +4 rows per step. The simulator draws speeds from ±1, ±2, ±3. Each world has constant speed. The search is given horizontal bands and three possible destinations in the row below. It learns separate maps for each action.

Of 2,790,792 moves, 525,811 entered a region with a different rule under the current field. Exact movement requires both cells to match before and after. Boundary rows touch a change in rule. The gates require 5% activity and at least 100 crossings per world, 90% speed recovery, 95% for movement within and across regions, 95% for boundary, interior and final motion IoU, and 80% exact trajectories. Crossing and final motion gains over frozen and reverse extrapolation must exceed two paired standard errors across worlds.

[Scored record and graphs](summary.json) · [Implementation](../../binary/scope_drift.py) · [Tests](../../binary/test_scope_drift.py)

Run `python binary/scope_run.py results/109-drift --audit` to replay the recorded models and check the decisions.
