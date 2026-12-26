# Round two: one more step of the closure

Written before any large round-two run and before round one's results were complete.

**Idea.** States should merge only if no allowed sequence of observations tells them apart. That set is found by repeating: add what each next observation reveals until nothing new appears (R136 in `docs/quantum.md`). Round one stops after one observation. This stops after two. It is still not the full closure, it merges equal states rather than using linear combinations, and it contains no quantum states or amplitudes.

**Trap world (`trap.cpp`, done).** The label is the parity of p squares, 10% wrong. Squares are read in a fixed order to isolate merging. Prediction: order k solves it exactly when k >= p - 1. All 16 cells agreed across 5 seeds. The world was constructed to show this failure.

**Pilot (4 million boards, 3 machines).** No gain in best moves from order two. One arm timed out.

**Large run.** Connect Four self-play as in round one, same sizes, exam seed 992277.

| Arm | Merge test | Question chosen by |
|---|---|---|
| closure2 | two observations | two observations |
| one-step-look2 | one observation | two observations |
| small-look2 | none, states matched to closure2 | two observations |
| tree-look2 | none | two observations |
| one-step | one observation | one observation (round one's learner) |

1. closure2 beats one-step-look2: the extra closure step helps by itself.
2. closure2 beats small-look2 at matched states.
3. closure2 beats one-step overall.

Same rule as round one: two standard errors and the same sign on all seeds. Misses are reported.
