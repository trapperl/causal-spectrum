# 089 · Can eight observed transitions teach a fourth law that transfers to a new board?

**Yes. All four required checks passed.** The learner had never seen this kind of sand. By its third observed step it predicted the new law almost perfectly, and with learning frozen it carried that over to a fresh board, 99.7% right on the cells that set the new law apart.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Does it learn the new law?** | At least 80% right on new-law cells, last two learning steps | 99.8% | Met |
|  | Gain over the first learning step | +99.79 ± 0.02 points | Supported |
|  | Gain over learning without the command | +34.93 ± 1.32 points | Supported |
|  | Gain over picking a familiar material | +99.79 ± 0.02 points | Supported |
|  | Gain over assuming nothing moves | +45.96 ± 0.07 points | Supported |
| **Does it carry over to a new board?** | At least 80% right on new-law cells | 99.7% | Met |
|  | Gain over learning without the command | +28.76 ± 0.28 points | Supported |
|  | Gain over picking a familiar material | +99.68 ± 0.02 points | Supported |
|  | Gain over assuming nothing moves | +43.00 ± 0.06 points | Supported |
| **Is movement right on the new board?** | Movement score at least 0.80 | 0.994 | Met |
|  | Gain over learning without the command | +0.404 ± 0.002 | Supported |
|  | Gain over picking a familiar material | +0.629 ± 0.001 | Supported |
|  | Gain over assuming nothing moves | +0.994 ± 0.000 | Supported |
| **Is there enough to score?** | At least 5% of cells moving and 5% new-law cells | 21.9% and 21.4% | Met |

Averages are over 24 independent episodes, each with its own learner, ± one standard error. New-law cells are those where all three familiar materials would predict wrong. Supported means better by more than two standard errors, and adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/089-unfamiliar-physics.md) · [Design](../../binary/ADAPT.md)

## What to notice

- **Two observations were enough.** The learner was 53.4% right on new-law cells after one observation and 99.5% after two. It stayed there.
- **The command mattered.** Without it, a learner with identical updates reached only about 71% on the new board. The new sand moves the way it is pushed, so a learner that ignores the command cannot tell which way a grain will go.
- **Picking among familiar materials could not adapt.** Its movement score stayed near 0.37.
- **Uncorrected forecasts held up reasonably.** After eight self-fed steps on the new board the movement score was 0.878, against 0.994 when each step started from the real board.
- **It learned fast because it was told what to look at.** It reused the ten inputs chosen in 081 and was told when to learn and when to stop.

## The test

The learner is a set of lookup tables. Each table looks at some inputs together and stores whole-number votes for each answer, based on how often that answer followed in training. Votes are added up and the highest total wins. It is the same learner as in 070–086.

The fourth material is new: a grain slides diagonally down in the pushed direction when the side and landing cells are free. Otherwise it stays put, even if the cell below is empty. Only the scorer simulates it.

Each of 24 episodes has a learning board and a separate test board, both 128 × 128 with walls, stones and sand added and removed on a fixed schedule.

1. **Learn.** For eight steps the learner predicts the next board, then sees the real one and adds the observed cells to its own fresh counts, 15,624 cells per step and 124,992 in all. It starts from the 081 normal material and reuses 081's ten inputs, without the material code.
2. **Freeze.** Its counts are locked before it sees the test board.
3. **Transfer.** It predicts eight single steps on the test board from the real previous frames, and separately one eight-step forecast from its own predictions.

| Comparison | What it does |
|---|---|
| Learner without the command | Same updates, but the command input is always zero |
| Best familiar material | Keeps whichever of the three 081 materials fit the last learning step best |
| Nothing moves | Repeats the current board |

## Scores

**Learning curve.** Each step is predicted before it is observed, then used to update.

| Step | Cells moving | New-law cells right: **Learner** | Learner without the command | Best familiar material | Nothing moves | Movement score: **Learner** | Learner without the command | Best familiar material | Nothing moves |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 18.8% | 0.0% | 0.0% | 0.0% | 62.7% | 0.326 | 0.305 | 0.326 | 0.000 |
| 2 | 20.1% | 53.4% | 56.4% | 0.0% | 60.5% | 0.382 | 0.323 | 0.344 | 0.000 |
| 3 | 21.9% | 99.5% | 71.5% | 0.0% | 56.9% | 0.990 | 0.593 | 0.363 | 0.000 |
| 4 | 22.3% | 99.6% | 56.5% | 0.0% | 56.2% | 0.991 | 0.366 | 0.368 | 0.000 |
| 5 | 22.9% | 99.6% | 63.3% | 0.0% | 54.9% | 0.993 | 0.509 | 0.375 | 0.000 |
| 6 | 23.1% | 99.8% | 56.6% | 0.0% | 54.5% | 0.996 | 0.390 | 0.379 | 0.000 |
| 7 | 23.4% | 99.8% | 73.3% | 0.0% | 53.9% | 0.996 | 0.661 | 0.381 | 0.000 |
| 8 | 23.5% | 99.8% | 56.4% | 0.0% | 53.8% | 0.995 | 0.395 | 0.383 | 0.000 |

Step 1 is predicted before any observation, so the learner starts from the 081 normal material.

**New board, frozen learner**

| Test | New-law cells right: **Learner** | Learner without the command | Best familiar material | Nothing moves | Movement score: **Learner** | Learner without the command | Best familiar material | Nothing moves |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eight one-step forecasts from the real board | 99.7% | 70.9% | 0.0% | 56.7% | 0.994 | 0.590 | 0.365 | 0.000 |
| Last step of an eight-step forecast, uncorrected | 94.5% | 50.9% | 72.3% | 50.7% | 0.878 | 0.051 | 0.197 | 0.000 |

**Why the familiar materials score zero on new-law cells.** A cell counts as new-law only when all three familiar materials would get it wrong. A model that can only pick a familiar material is wrong there almost by definition. The learner without the command and the movement score over all cells are the fairer comparisons. About half of the new-law cells do not change under the new law, which is exactly the share that assuming nothing moves gets right.

## Size and speed

| | Stored bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| 081 sand model | 2,078,565 | 103,914 | 3,589.9 ms | 108.1 ms | 42.0 ms | 10.2 ms |

Each learner held 1,417,176 bytes of counts while learning and deploys a 59,049-byte table. Updating took 3.50 s on the CPU and 0.63 s on the GPU in all, and lookups 0.15 s and 0.12 s. CPU and GPU agreed on all counts and 68,024,448 update votes. Choosing positions for the 081 model ran once on the CPU and took 0.14 s, which is not included above. Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `1be5d7ddc0e91e57e6970580bab61908a9abc929` |
| Tests | All 182 passed, 27 shared, 27 from 073–075, 25 from 076–078, 28 from 079–082, 20 from 083–084, 28 from 085–086 and 27 new, none skipped |
| Smoke check | 531,441 integer votes identical on CPU and GPU, reference digest matched, 47 s estimated for the full stage |
| CPU and GPU comparison | The trained model was identical, and so were all 531,441 integer votes in the full run |
| Review | Recomputed the comparisons and decisions from the saved record. It did not repeat the training |
| Seeds | 18899800 for smoke, 18900000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 9.42 s for the full stage, 23 s in all including tests and review |
| Peak memory | 898 MiB CUDA reserved, 1,449 MiB host |
| GPU lock | Held for the whole batch from outside the runner, which does not take it itself |

## Limits

- People supplied the inputs to look at, when to learn and when to stop. The learner did not detect the new material on its own.
- The new law is local and uses the same neighbourhood as the familiar ones.
- Whether the updated counts still handle the familiar materials was not tested.
- This is one simple simulator with fixed local rules.
- It trained once, so the errors shown do not cover a different training run.
- No neural network was compared.
- No correction was made for multiple comparisons.
