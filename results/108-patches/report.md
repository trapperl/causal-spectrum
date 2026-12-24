# 108 · Three hidden rules in an irregular two-dimensional field

**Passed with longer calibration.** Observing 96 independent scenes per command recovered every spatial link in 24 worlds. With eight per command, link accuracy averaged 81.51% and no 32-step forecast stayed perfect.

| Map used on fresh boards | Exact paths / 48 | Interior motion IoU | Boundary motion IoU | Exact crossings | Exact collisions |
|---|---:|---:|---:|---:|---:|
| 96 scenes per command | 48 | 100% | 100% | 100% | 100% |
| 8 scenes per command | 0 | 20.62% | 18.57% | 22.97% | 0.08% |
| One global direction per command | 0 | 20.58% | 15.91% | 17.20% | 0.77% |
| Map shifted by half a board | 0 | 15.83% | 13.87% | 12.36% | 1.63% |
| True links, diagnostic | 48 | 100% | 100% | 100% | 100% |

A 48 × 48 torus contains 36 irregular Voronoi regions assigned three motion laws. The source region determines the displacement. The learner is given three possible destinations one row down. It counts how often departures and arrivals coincide for each cell and command separately. The resulting map uses 4,608 bytes per world. Both budgets use another eight independent scenes per command to fit a 102 graph, making 208 total training transitions for the long version and 32 for the short version. The graph receives the current state, action, destination state and potential arrival counts capped at two at both sites. It learns the collision response. This experiment supplies more structure than 107.

Two complementary paths were fixed before revealing transfer outcomes. A boundary cell has a neighbor of another material among the eight surrounding cells. For each of 69,980 crossings and 23,981 collisions, every participating source and destination must be correct before and after. The hidden layout remains fixed.

Required scores were 90% for each interior, boundary and event measure, 95% terminal motion IoU, 80% exact paths and 5% activity. There had to be at least 50 crossings and 50 collisions per world on average. All five motion and event measures needed gains above two paired standard errors over global and shifted controls. Boundary motion also had to improve over short calibration.

[Scored record](summary.json) · [Implementation](../../binary/scope_patches.py) · [Tests](../../binary/test_scope_patches.py)

Run `python binary/scope_run.py results/108-patches --audit` to check the record.
