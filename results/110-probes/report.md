# 110 · Discover a new field with six designed boards per command

**Passed.** A single frozen graph transferred to 24 unseen layouts. Six controlled observations per command recovered all 110,592 links and matched 96 ordinary observations per command. The candidate predicted all 48 paths of 32 steps exactly. This used 16 times fewer observations to identify each new map than the longer reference condition.

| Map observations per command | Links correct | Boundary motion IoU | Exact crossings | Exact collisions | Exact paths |
|---|---:|---:|---:|---:|---:|
| 6 spaced | 100% | 100% | 100% | 100% | 48/48 |
| 6 shuffled | 77.69% | 14.92% | 16.34% | 12.69% | 0/48 |
| 6 ordinary | 74.40% | 15.14% | 17.28% | 11.33% | 0/48 |
| 96 ordinary | 100% | 100% | 100% | 100% | 48/48 |
| True links | 100% | 100% | 100% | 100% | 48/48 |

## Where the advantage comes from

The experimenter supplies the probes and the three candidate destinations. On the 48 × 48 torus, partition source cells by row parity and by column modulo three. Place 384 grains in one group at a time, leaving every other cell empty. Each source appears once. The next row is empty, and the three possible destinations of one grain cannot overlap the possible destinations of another. A single observed arrival therefore identifies the link unambiguously. The shuffled control has the same number of grains per board and visits every source exactly once, while losing the separation guarantee. This is a controlled intervention. The model did not invent the probe design.

On one separate training layout the graph learned the collision response from eight ordinary scenes per command after identifying that layout with spaced probes. Every transfer condition uses this same frozen graph. Each new layout still needs its own 4,608-byte link table. The graph receives the current state, command, inferred destination state and capped proposal counts, as in 108. Each test scene is fresh. All five complementary forecast pairs were fixed before scoring.

The test required zero wrong links, 95% exact paths, 98% interior, boundary, crossing, collision and terminal scores, and 50 crossings and collisions per world on average. Gains in boundary motion and the two event scores had to exceed two paired standard errors versus shuffled and ordinary short calibration. The boundary lower bound versus long calibration had to exceed −0.01. There were 71,676 crossings and 24,850 collisions.

[Record and frozen graph](summary.json) · [Implementation](../../binary/scope_probes.py) · [Tests](../../binary/test_scope_probes.py)

Run `python binary/scope_run.py results/110-probes --audit` to check the recorded evidence.
