# 098 · How quickly can a new rule be learned?

**Passed all four checks.** Each of 24 independent worlds drew an unknown stride with replacement. Each learner started fresh and selected ten inputs in a 13 × 13 window plus the command. Two complementary 32-step forecasts started on a new board. All paths were locked before revealing the outcomes.

| Observed transitions | Motion IoU at step 32 | Exact paths out of 48 |
|---|---:|---:|
| 1 | 3.18% | 0 |
| 2 | 98.95% | 0 |
| 4 | 99.64% | 6 |
| 8 | 99.87% | 17 |
| 8 under a different law | 11.89% | 0 |

One transition contributes 4,096 cell labels. Eight transitions use four boards, each seen under both commands. The second exposure adds a command and doubles the sample size, so this comparison cannot isolate their individual effects. Exact paths reveal small errors that a high motion score can hide.

[Scored record](summary.json) · [Implementation](../../binary/reach_blind.py) · [Batch and reproduction](../../binary/REACH.md)
