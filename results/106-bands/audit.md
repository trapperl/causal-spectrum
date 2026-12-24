# 106 · Why two forecasts diverged

**Both misses came from the same tied address in world 20600003.** The [original result](report.md) remains 46/48. A [post-score replay](replay.json) of the same 24 worlds got 48/48 after changing just one table entry. No graph was retrained.

The model groups cells by command, current state and row before choosing which neighbor to read. For command 0, a grain in row 39 (counting from zero) appeared 46 times in the eight observed transitions. Each time the cell below was empty and the grain moved. The current cell and the one below both gave a constant input and a constant outcome.

| Offset in the 13 × 13 window | Address | Observed inputs | Next states at the origin | Integer score |
|---|---:|---|---|---:|
| Current cell | 84 | 46 grains | 46 empty | 2,886,372 |
| One row down | 97 | 46 empty | 46 empty | 2,886,372 |

These were the only two maxima. The original first-maximum rule picked 84. The graph was already conditioned on the current state, so reading it again could never distinguish a blocked grain from one that could move.

The [replay](../../binary/bands_audit.py) scans all stored routes for which an empty cell or a grain selected itself. It reconstructs the scores for these groups from calibration alone. When the center ties for best, it takes the first other maximizer. No target outcomes or diagnostic addresses enter this selection. It freezes both forecasts before scoring and checks the original inputs, truth, forecast and event counts against the record.

Only the entry above changed. Cell errors accumulated across all 32 steps dropped from 7,534 and 9,846 to zero and zero. The revised prediction hash equals the reference hash. The other 23 worlds kept the same routes. This rule was chosen after inspecting the misses. Its effect on fresh data remains untested, and a tie can involve multiple plausible neighbors.

Run `python binary/bands_audit.py` from the repository root. The original study code and scored record are unchanged.
