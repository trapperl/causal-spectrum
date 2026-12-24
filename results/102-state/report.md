# 102 · Condition on the command and the current cell

**Passed all four checks.** The graph that asks for the command and then the current cell learned an exact two-stride rule in all 24 worlds. It predicted every cell correctly along all 48 fresh 128-step paths. Each of the four learners saw the same eight consecutive transitions in each world.

| Supplied first questions | Exact local rules / 24 | Exact paths / 48 | Terminal motion IoU | Median graph bytes |
|---|---:|---:|---:|---:|
| None, original 099 | 11 | 24 | 99.74% | 166 |
| Command | 4 | 12 | 97.24% | 158 |
| Current cell | 11 | 24 | 99.99% | 154 |
| Command then current cell | 24 | 48 | 100% | 90 |

For each command and current cell type, the learner fits a separate 099 decision graph using integer agreement to choose the remaining inputs. No displacement or jump length is supplied. A cell can be empty, occupied by a grain or blocked. The two fixed questions are a design choice. They give each branch its own depth budget, so ordering and extra capacity can both contribute. The byte figure covers the root and nodes of one serialized predictor. It excludes training data and interpreter code.

A transition contains 4,096 labeled cells. Each fit used 32,768 labels. Fresh boards and complementary action paths were shared across methods. All forecasts were locked before scoring. The separate rule audit tested both commands and every combination of five relevant three-state cells, including all possible answers to any additional questions. The 24 worlds can share strides. Each model was fitted from scratch.

The target was at least 80% exact rules and paths, 0.98 terminal motion IoU, 5% activity and gains on exact paths exceeding two paired standard errors over the original and command-first graphs. The gains were +50.00 ± 10.43 and +75.00 ± 9.03 percentage points respectively across worlds. This result is specific to this grid family.

[Record and graphs](summary.json) · [Implementation](../../binary/scope_state.py) · [Tests](../../binary/test_scope_state.py)

Check the record with `python binary/scope_run.py results/102-state --audit`.
