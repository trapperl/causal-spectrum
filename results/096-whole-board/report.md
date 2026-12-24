# 096 · Whole-board search

**Passed all six checks.** The [095 selector](../../binary/lag_core.py) could search 4,096 translated positions plus the command. Each of three separately fitted jump laws used ten selected inputs. The learner recovered all six necessary inputs for every law. Training used 64 boards of 64 × 64 cells. The 24 unseen 128 × 128 boards were shared across the three laws.

| Held-out measure | Whole board | 13 × 13 window | Six supplied inputs |
|---|---:|---:|---:|
| Motion IoU | 100% | 1.72% | 100% |
| Both commands correct on sensitive cells | 100% | 1.23% | 100% |
| Both wall probes correct | 100% | 0% | 100% |
| Motion IoU from step 15 to 16 | 100% | 0.024% | 100% |

The full search made zero errors in 18,874,368 self-fed cell predictions. The four distant offsets for each law were deliberately outside the small window. The experiment tests the ability to find translated dependencies. It assumes the same rule applies at every location.

[Scored record](summary.json) · [Implementation](../../binary/reach_field.py) · [Batch and reproduction](../../binary/REACH.md)
