# 103 · How well does the command-first graph learn different jump lengths?

**Missed.** The eight-move command-first graph reached the trajectory target for one- and three-stride jumps. For two strides it got 8 of 24 paths exactly right and finished with 97.12% motion IoU, below both targets.

| Jump distance | Command first, 2 observations | Command first, 8 | Command first, 32 | Original 099 graph, 8 | Final motion IoU, command first at 8 |
|---|---:|---:|---:|---:|---:|
| One stride | 16 | 20 | 18 | 18 | 100% |
| Two strides | 8 | 8 | 2 | 8 | 97.12% |
| Three strides | 22 | 20 | 18 | 5 | 98.11% |

Counts are exact 128-step forecasts out of 24 per length. Each of 12 independent worlds contributes two complementary command paths. The three lengths share starting scenes, stride and commands within each world. Each learner is fitted separately from a continuous 64 × 64 stream and transferred without feedback to an 80 × 80 board. Every path is committed before test outcomes are computed.

Averaging lengths within each world, the command-first graph at eight observations gained 23.61 ± 7.24 percentage points in exact forecasts over the original graph, and 13.89 ± 6.43 over its own 32-observation version. More consecutive observations did not reliably help. These measurements use one set of 12 worlds. They do not establish a general ranking of jump difficulty.

The eight-observation graph needed 80% exact paths, at least 0.98 final motion IoU and 5% activity on the first and last steps for each length, plus a pooled gain in exact paths over the original exceeding two paired standard errors. Activity and pooled gain passed.

[Record](summary.json) · [Implementation](../../binary/scope_range.py) · [Tests](../../binary/test_scope_range.py)

Check the record with `python binary/scope_run.py results/103-range --audit`.
