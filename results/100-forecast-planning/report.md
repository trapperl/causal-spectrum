# 100 · Plan from an uninterrupted observation stream

**Planning passed. The overall study missed its forecast and improvement checks.** The grouped graph learned from a continuous stream of moves in each of 24 worlds. It then forecast a fresh board without corrective observations.

| Transitions observed | Exact 128-step paths out of 48 | Final motion IoU |
|---:|---:|---:|
| 2 | 26 | 98.63% |
| 4 | 24 | 97.73% |
| 8 | 31 | 99.29% |

Eight transitions fell short of 80% exact paths. The gain over two was 10.42 ± 12.03 percentage points across paired worlds, below the two-standard-error criterion.

## Choosing actions

The eight-transition graph predicted the outcomes of 64 plans. Each plan holds each of six binary commands for two steps. For each of eight target tiles per board, the planner selected the plan predicted to leave the most grains in that tile. The simulator evaluated the full menu only after the choices were fixed.

| Method | Goals achieving the best count out of 192 | Mean grains |
|---|---:|---:|
| Full learned forecast | 188 | 24.969 |
| Best constant direction chosen in hindsight | 41 | 22.167 |
| Greedy after each two-step block | 26 | 21.750 |
| Reversed command interpretation | 3 | 18.245 |
| True best in menu | 192 | 24.995 |

Ties count as optimal. The model got 81 of 83 unique-best goals right. It lost five grains in total relative to the best plans. Only 1,034 of 1,536 full predicted final boards matched every cell. The 192 goals share 24 boards. The comparison uses one average per board. The experiment supplies both the plan menu and the objective.

[Scored record and graphs](summary.json) · [Implementation](../../binary/reach_control.py) · [Batch and reproduction](../../binary/REACH.md)
