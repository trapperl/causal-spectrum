# 106 · One graph across three hidden motion rules

**Passed.** Eight uninterrupted transitions revealed 6,143 of 6,144 relevant neighbor addresses across 24 worlds. A single 102 graph per world then predicted 46 of 48 fresh 32-step paths exactly. There were 233,889 true crossings between bands.

| Method | Interior motion IoU | Boundary motion IoU | Exact crossings | Final motion IoU | Exact paths |
|---|---:|---:|---:|---:|---:|
| Inferred addresses + 102 | 99.30% | 99.30% | 99.55% | 98.63% | 46/48 |
| Same addresses + 099 | 92.01% | 91.98% | 94.87% | 88.51% | 40/48 |
| Global addresses | 15.02% | 15.39% | 12.29% | 8.87% | 0/48 |
| Learned map shifted by 32 rows | 17.94% | 18.25% | 15.76% | 13.93% | 0/48 |
| True-address diagnostic | 100% | 100% | 100% | 100% | 48/48 |

A fixed layout has 12 unmarked horizontal bands on a 64 × 64 torus. A grain tries to move down one row and either follows the lateral command, reverses it or goes straight. The departure region governs each move. Grains can cross freely. A landing must be empty. Every grain in a given source row has the same displacement, so arrivals cannot collide in this study.

The learner receives the row grouping, two commands and three visible cell states. It uses integer agreement over 169 candidate positions to select one neighbor for each row, command and state. One graph learns to predict the next byte from that neighbor, the current state and the command. The stored address array costs 384 bytes per world in addition to the graph. The 099 control gets the same routed inputs. The global control pools over rows. The true-address diagnostic is isolated. New scenes share the hidden layout. Two complementary forecasts per world were locked before evaluating any future.

Boundary measurements include the rows on both sides of each interface. A correct crossing requires both source and destination to be correct before and after the move. Scores are means over 24 worlds. The required interior, boundary and crossing scores were 95%, final motion IoU 90%, exact paths 80%, activity 5% and 100 crossings per world on average. All four motion and crossing metrics required gains above two paired standard errors over global and shifted addresses.

[Scored record](summary.json) · [Source](../../binary/scope_bands.py) · [Tests](../../binary/test_scope_bands.py)

Check the recorded evidence with `python binary/scope_run.py results/106-bands --audit`.
