# 128 · What does the board itself buy?

On 1,024 regional practice worlds, a single designed observation gave **230 exact eight-step paths**, compared with **23** when choosing by coverage from eight boards. Both methods used the same constraint solver and untrained spatial vote. This CPU check uses no weights and no held-out worlds. The [registered experiment](HYBRID128.md) separately tests the trained models.

![What one extra board can settle](practice128.svg)

The diagram shows the first regional case in this check. The four observations establish the relation between commands, so both directions at each site become known together. The two right panels are alternatives. Each spends the same 36 grains and receives one reply. Designing the placement proves 72 more directions here, leaving 18 for the model to estimate.

## Paired practice results

Each stream has 1,024 worlds. Every row uses the exact equations and the same 26 possible command pairings. **Initial** uses the four observations alone. **Coverage** picks the original 126 candidate with the largest number of new private readings. **Designed** maximizes the number of unresolved directions probed on a universally readable board. It has a larger action space. Both choices are made before either response. Each decoder fills the remaining gaps using certified neighbors and enforces consistency with its own evidence.

| Practice stream | Observation | Certified links out of 288 | Unique mask | Motion IoU | Exact board pairs | Exact paths |
|---|---|---:|---:|---:|---:|---:|
| Familiar | Initial | 188.96 | 1,024 | 0.9048 | 119 | 6 |
| Familiar | Coverage | 215.79 | 1,024 | 0.9335 | 227 | 28 |
| Familiar | Designed | 261.04 | 1,024 | 0.9750 | 589 | 241 |
| Regional | Initial | 188.76 | 1,015 | 0.9051 | 119 | 6 |
| Regional | Coverage | 215.84 | 1,024 | 0.9343 | 242 | 23 |
| Regional | Designed | 260.94 | 1,024 | 0.9749 | 575 | 230 |

| Eight-step paths | Both exact | Coverage alone | Design alone | Neither exact |
|---|---:|---:|---:|---:|
| Familiar | 19 | 9 | 222 | 774 |
| Regional | 15 | 8 | 215 | 786 |

Certified links are means. Unique mask counts worlds in which only one of the 26 possible relations remained. Motion IoU compares the predicted changes to the actual changes. Exact board pairs require both one-step forecasts to match the entire board. Exact paths require every cell right for all eight steps. All constrained maps replayed their observations and every certificate matched the synthetic truth.

The initial observations already singled out a pairing in 1,015 of the 1,024 regional worlds. Either extra observation settled the other nine. The main difference was how many **local** directions the reply resolved. The designed board left about 27 links unresolved on average, compared with 72 for coverage. In eight regional cases only coverage yielded an exact path. A higher number of measured directions does not guarantee a better trajectory in every world.

## Reproduction

[Source](practice128.py) · [Run request for the separate trained comparison](../requests/128-hybrid.md)

This descriptive check was run after the code and request were frozen. It leaves their choices unchanged. Use Python 3.12 and NumPy 2.3.5 from the project root. The two practice roots are 15800128 and 15800129, batches 2 through 17 with 64 worlds each. The figure uses the first regional world of batch 2. No checkpoints or GPU are required.

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python binary/practice128.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python binary/practice128.py --svg | cmp - binary/practice128.svg
~~~
