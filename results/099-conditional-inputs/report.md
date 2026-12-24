# 099 · Choose inputs separately on each branch

**Missed the overall criterion.** With two commands applied to the same board, all 48 self-fed forecasts were exactly right through step 32. With two consecutive moves on one board, only 32 of 48 stayed perfect. The required exact fraction was 80% in each condition.

| Learner | Paired exact paths | Consecutive exact paths | Consecutive terminal motion IoU |
|---|---:|---:|---:|
| Group equivalent symbols on each branch | 48 | 32 | 99.65% |
| Keep the three symbols separate | 12 | 6 | 98.38% |
| Ten-input prefix voter | 0 | 1 | 97.24% |

Both conditions use 8,192 cell labels. Each world contributes two paths. The grouped graph had a median size of 138 bytes in each condition. The grouped method improved exact paths over both controls by more than two paired standard errors in each condition.

After scoring, an independent local decoder checked all 486 combinations of the five relevant three-state cells and two commands. All 24 paired graphs and 15 of 24 consecutive graphs matched the true local rule for every combination. This applies to these fitted graphs in this synthetic family. The learner still receives a fixed search window and commands.

[Scored record and graphs](summary.json) · [Implementation](../../binary/reach_branch.py) · [Demo and reproduction](../../binary/REACH.md)
