# Does merging boards that behave alike build a better player?

[Round-one protocol](../../../binary/equiv/PROTOCOL.md) · [Round-two protocol](../../../binary/equiv/PROTOCOL2.md) · [Round-one numbers](round1.json) · [Round-two numbers](round2.json) · [Learner](../../../binary/equiv/learner2.h)

**Mostly yes, on Connect Four.** An integer learner that merges states with the same outcomes in every next-observation context matched an unmerged decision tree with 48% as many states. When both also chose questions by looking two squares ahead, the merging player scored 0.9 points higher with 40% fewer states. **Requiring agreement after two observations before merging did not help.** It was 0.5 points worse.

The learner uses no gradients, backpropagation, floating point or transformer. It sees 42 raw squares and the results of its own games. Game rules and the exact solver used for scoring sit outside it.

## Method

A state is a set of boards that gave the same answers so far. Each state asks about one square. Two states merge when their win, draw and loss counts are indistinguishable, within a fixed tolerance, in every (square, answer) context. The controls change only what gets merged.

Each player has 8 machines and trains for 20 generations of 430,000 self-play games, about 165 million boards. There are 3 seeds per arm. The score is the share of 10,000 solved positions where the player keeps the best possible result. Each round has its own positions, so scores should not be compared across rounds.

A gain needs two standard errors over positions and the same sign on all three seeds. Differences below are in percentage points ± one standard error. States are totals over 8 machines.

## Round one: does the merging rule matter?

| Player | Best moves | States |
|---|---:|---:|
| **Full contextual merging** | **69.98%** | 1.19M |
| Tree, no merging | 69.94% | 2.49M |
| Merging scrambled among similar states | 68.43% | 1.67M |
| Tree limited to about full's states | 67.35% | 1.24M |
| Merging on overall outcomes only | 52.32% | 0.03M |

| Fixed prediction | Result | Outcome |
|---|---|---|
| Full beats scrambled merging | +1.55 ± 0.25 | Supported |
| Full beats a tree of about the same size | +2.64 ± 0.25 | Supported |
| Full is within 1 point of the tree with at most half its states | +0.04 ± 0.24, 47–48% of the states | Supported |
| Full improves from generation 10 to 19 | +1.73 ± 0.25 | Supported |

Full did not beat the tree outright on best moves. It won 51–56% of their 10,000-game matches in each seed. The scrambled control ended with 40% more states than full, so it is not matched on size.

## Round two: does a second step of the closure help?

| Merge test | Questions | Best moves | States |
|---|---|---:|---:|
| **One observation** | two ahead | **71.72%** | 1.86M |
| Two observations | two ahead | 71.20% | 2.02M |
| None (tree) | two ahead | 70.79% | 3.07M |
| None, about the two-observation player's size | two ahead | 69.82% | 2.10M |
| One observation (round one's learner) | one ahead | 69.73% | 1.20M |

| Fixed prediction | Result | Outcome |
|---|---|---|
| Two-observation merging beats one-observation merging | −0.52 ± 0.24, negative on every seed | **Not supported** |
| Two-observation merging beats a tree of about the same size | +1.38 ± 0.24 | Supported |
| Two-observation player beats round one's learner | +1.46 ± 0.26 | Supported |

**The best player** used one-observation merging with two-ahead questions. It beat the full tree by 0.93 ± 0.25 points, on every seed, with 40% fewer states, and won 56–58% of match points. It beat round one's learner by 1.99 ± 0.26 with 55% more states. These two comparisons were not among the fixed predictions, but they meet the same standard: more than two standard errors and the same sign on all three independently trained seeds.

A possible reason for the miss is that the stricter test splits states that belong together, leaving less evidence in each. This was not tested.

## A world where the second step is necessary

`trap.cpp` hides the label in the parity of 1 to 4 squares, with 10% of labels flipped. Merging after k observations should solve parity of p squares exactly when k ≥ p − 1. All 16 cells matched over 5 seeds. For parity of three, one step scored 50% and two steps 90%, the ceiling, with 25 states against 8,191 for the tree. The world was built to show this, so it checks the mechanism and says nothing about other tasks.

## Limits

- One game, three seeds and one shared set of positions per round. The standard errors cover positions, not seeds.
- About 70% best moves is far from perfect play, and progress was flattening.
- This is a tolerance-based statistical version of [contextual equivalence](../../../docs/context.md), stopped after one or two observations. It is not the full closure in [R136](../../../docs/quantum.md): it merges equal states and does not use linear combinations. Nothing here is a quantum computation.
- Merging decision-tree states is related to decision jungles and automaton state merging. No comparison with those methods or with neural networks was run.
- The protocols were written before each large run but published with the results, so outside readers cannot verify that order.

## Run

- Both runs completed. The solver matched minimax on 400 positions, tallies matched direct counts, and training gave the same machine at different thread counts.
- Round one took 3 h 39 min on 28 CPU threads. Round two took about 10 h 40 min in two parts. It reached its time limit, then resumed from the last finished player. The 16 generations it repeated were identical in every logged count.
- A smoke run scored part of the first planned exam set, so round one used a new one. The round-two pilot showed no gain from the second step, and one of its arms timed out.
- Model files and raw logs are not published. The JSON files hold every generation, match and paired count.

From `binary/equiv`:

```
g++ -std=c++20 -O3 -march=native -fopenmp giant.cpp -o giant
g++ -std=c++20 -O3 -march=native -fopenmp round2.cpp -o round2
mkdir one two
EXAM=991177 ./giant one 33000 3 20 430000 8 10000
EXAM=992277 ./round2 two 33000 3 20 430000 8 10000
```

An AVX-512 CPU with VPOPCNTDQ is required. Rerun the second command if it prints `time limit`.
