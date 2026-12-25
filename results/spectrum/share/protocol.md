# Two learners, one batch budget · Milestone 4, step 4

The user-visible failure is a missed 32-move goal when either learner applies only its own past experience. Test whether exchanging one measured rule fixes such a miss, preserving earlier skills. No new training or adjustments to the saved transformer benchmark. Development used seeds 120971 and 120972, including scoring all arms on 120971. Freeze the protocol, policy, generator and scorer before fresh scoring.

## Cases

Run five independent batches seeded 78534000 through 78534004. A batch is twelve successive target layouts. Each has its own random horizontal field and a reachable 32-move goal with 144 pieces. The two independent source layouts have distinct random horizontal and vertical fields. Each learner can infer a 576-bit map of where its two directions differ. On ten targets each column of this relation comes from a hidden choice of source A or B, shifted down by a hidden 0, 6, 12 or 18 rows with wraparound. One further target changes six signs after mixing. Another has a new unrelated law. Shuffle the order. Neither the choice, shift, condition, seed, actual map, generating actions nor simulator score is supplied to the planner.

This is a designed family. We supply the column composition and shift hypothesis class. The masks and which pieces apply must come from evidence. All methods can learn new templates from all fully measured earlier target columns in their own memories. No hints or learning from actual goal execution. Each batch begins again from scratch.

## Equal allowances

All methods have 84 observation credits per batch. One reset returning a binary 24×24 board costs one. Transmitting a packet also costs one per started 72 bytes, the size of one packed reply. B's 113-byte packet costs two credits. This is a declared accounting choice. Count all training, all verification and every additional target reset. Report actual use and unused allowance. CPU is a separate shared ceiling of 90 process seconds per arm per batch including both sides for the pair, including B's child process. Exceeding it invalidates the comparison. Use one thread per numerical library, up to three independent workers. No GPU. Each target has the same width-16 first search and at most one width-24 guided retry with up to 17,920 ranking updates. Record actual work and CPU. Equal ceilings do not ensure equal usage.

| Method | Source resets | Wire credits | Target allowance | Information access |
|---|---:|---:|---:|---|
| Pair | 16 | 2 | 66 | B sends its rule once to A |
| A alone | 8 | 0 | 76 | A's training source |
| B alone | 8 | 0 | 76 | B's training source |
| Silent pair | 16 | 0 | 68 | Alternate targets, no exchange, 34 each |
| Target only | 0 | 0 | 84 | All credits available to learn on deployment |
| Centralized | 16 | 0 | 68 | One learner can access both source histories |

Every method reserves five readings for each layout. Learn the horizontal field in four and design a fifth to distinguish the vertical predictions. If any column is unsupported or ambiguous, or the inferred map contradicts the reachable goal, draw up to three additional readings from the remaining reserve, in arrival order. All have the same planner and readout. Assess strict abstention when the initial check fails and the map remains incomplete. Even then run a best-guess plan and count actual successes against the pair. Extra evidence and compute cannot be moved between batches.

## Outcomes

Primary demonstration requires at least one fresh mixed target where the pair uses both learned masks, has a uniquely supported five-reading map that agrees with the simulator, predicts and reaches the goal with every step right, and A, B and the silent pair all actually miss. Count every such case. Separately count those also missed by the target-only learner. Show the first qualifying example in seed and target order, preferring one also missed by target-only. Report reverse losses and central results. This is a test of complementary information in tested policies. A lone learner with both histories can perform the same computation. Eight freely allocated readings fully measure one isolated target.

Report exact goals, fully correct paths to goal, forecast errors, unsupported guesses, false transfers (accepted but wrong map), memory growth, loss of support after withdrawal and source or target regressions after reload. Check predictions before scoring through the independent simulator. Withdraw the received rule, distinguish lost support from an actual changed prediction, then verify exact reinstatement. Score totals descriptively. Within a batch the goals share training and reserves. Count five independent training runs, not sixty independent comparisons.
