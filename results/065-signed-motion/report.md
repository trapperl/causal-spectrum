# 065 · Predict how far a push will move each joint

**It predicts how far, but it did no better than assuming every pendulum responds to the motor alike.** Average error at 0.20 seconds was 48.97 mrad, about 2.8 degrees and half that of a method that knows only the direction. But swapping its motor response for one average response, the same for every pendulum, was slightly better. That planned check failed.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Can it predict how far? | Movement, 0.20 s, error at least 20% below direction only | 49.7% below | Met |
|  | Movement, 0.20 s, against direction only | +48.32 ± 0.91 mrad | Supported |
|  | Movement, 0.20 s, against only the push | +83.29 ± 1.50 mrad | Supported |
|  | Movement, 0.20 s, against ignores the push | +68.60 ± 0.41 mrad | Supported |
|  | Movement, 0.20 s, against shuffled | +90.72 ± 1.68 mrad | Supported |
|  | Movement, 0.20 s, against keeps going | +256.58 ± 4.63 mrad | Supported |
|  | All four within 100 mrad at 0.20 s, at least half of pendulums | 1,408 of 2,048 (68.75%) | Met |
| **Does it beat one shared motor response?** | Effect of the push, 0.20 s, against same response for all | −1.79 ± 0.57 mrad | **Adverse**, **not met** |
|  | Movement, 0.20 s, against same response for all | −0.57 ± 0.11 mrad | **Adverse**, **not met** |
| Do seven bits per reading beat one? | Movement, 0.20 s, against one bit each | +22.09 ± 0.62 mrad | Supported |
| Is it close to full numbers? | Movement, 0.20 s, no more than 5 mrad worse | −0.90 ± 0.23 mrad, bound −1.37 | Met, though **adverse** |
| Does it last to 0.50 s? | Movement, 0.50 s, against direction only | +56.72 ± 0.62 mrad | Supported |
|  | Movement, 0.50 s, against only the push | +100.44 ± 1.47 mrad | Supported |
|  | Movement, 0.50 s, against ignores the push | +78.08 ± 0.57 mrad | Supported |
| Later comparisons (reported) | Movement, 0.50 s, against same response for all | −1.00 ± 0.19 mrad | **Adverse** |
|  | Movement, 0.50 s, against full numbers | −0.56 ± 0.32 mrad | Inconclusive |
|  | Effect of the push, 0.50 s, against same response for all | −2.66 ± 0.52 mrad | **Adverse** |
|  | Effect of the push, 0.50 s, against full numbers | −1.55 ± 0.43 mrad | **Adverse** |

Errors are in milliradians (mrad); 100 mrad is about 5.7 degrees. Each gain is the other method's error minus this one's, ± one paired standard error over 16 blocks, so positive means the learner was better. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Every prediction](evidence.json) · [Request](../../requests/065-signed-motion.md) · [Design](../../binary/TRAVEL.md)

## What to notice

- **The failed check is a small but clear loss.** On the effect of switching the push, the learner was off by 46.39 mrad and the shared response by 44.60. It lost at 0.50 s as well. This run does not support a claim that the learner predicts each pendulum's own response better than an average one.
- **What the learner adds is where the pendulum is heading.** Knowing only the push gives the same push effect as the shared response, yet its movement error was 132.26 mrad.
- **The two joints differed.** Looked at after scoring, the learner's push effect against the shared response was +1.91 ± 0.53 mrad for the shoulder and −5.49 ± 0.93 for the elbow. This split was not planned, so treat it as a lead.
- **Seven bits per reading clearly beat one**, 48.97 mrad against 71.06.
- **Full numbers were slightly better**, by 0.90 mrad at 0.20 s. That is well inside the 5 mrad allowance, but it is a real loss. They were also better on the push effect at both times. The movement difference at 0.50 s was inconclusive.
- **A good distance does not guarantee the right direction.** All four distances were within 100 mrad for 68.75% of pendulums, and all four directions were right for 68.07%. Small movements can easily be given the wrong sign.

## The test

This is the setup from 064, with distances instead of directions. The learner gets four quick readings of a new moving double pendulum. It predicts how far each joint angle will change after 0.20 and 0.50 seconds, if the motor pushes left and if it pushes right.

Its memory holds 4,096 other pendulums, each seen with one push. It finds the 15 most similar histories for each push and takes the middle value of what happened. All predictions are saved before the simulator plays out either push.

**Effect of the push** is the difference between the right-push and left-push movements. It tests whether the learner knows how strongly this pendulum responds to the motor.

| Method | What changes |
|---|---|
| Bits | Seven yes/no answers per reading, 112 bits per history |
| Direction only | Keeps the learner's directions, but uses a typical distance for each |
| Same response for all | Keeps the learner's midpoint between the two pushes, but uses one average push effect for every pendulum |
| One bit each | One yes/no answer per reading |
| Full numbers | Same readings and voting, but compares the actual numbers |
| Ignores the push | Pools both halves of the memory |
| Only the push | Ignores the motion and gives the typical movement for each push |
| Shuffled | Outcomes mixed up within each push |
| Keeps going | Assumes each joint keeps its last speed |

## Scores

**Error**

Average error in mrad. Lower is better.

| | Movement, 0.20 s | Movement, 0.50 s | Effect of the push, 0.20 s | Effect of the push, 0.50 s |
|---|---:|---:|---:|---:|
| Bits | 48.97 | 55.04 | 46.39 | 59.37 |
| Direction only | 97.29 | 111.75 | 120.92 | 136.99 |
| Same response for all | 48.40 | 54.03 | 44.60 | 56.71 |
| One bit each | 71.06 | 83.35 | 54.98 | 68.18 |
| Full numbers | 48.07 | 54.48 | 45.05 | 57.82 |
| Ignores the push | 117.57 | 133.12 | 224.70 | 253.61 |
| Only the push | 132.26 | 155.47 | 44.60 | 56.71 |
| Shuffled | 139.69 | 162.83 | 74.97 | 92.97 |
| Keeps going | 305.55 | 688.88 | 224.70 | 253.61 |

**Success rates**

| | All within 100 mrad, 0.20 s | All within 200 mrad, 0.50 s | Both of these | Push effect within 100 mrad, 0.20 s | All directions right, 0.20 s |
|---|---:|---:|---:|---:|---:|
| Bits | 68.75% | 93.12% | 67.09% | 82.37% | 68.07% |
| Direction only | 10.89% | 58.35% | 8.45% | 8.50% | 68.07% |
| Same response for all | 71.73% | 93.21% | 70.41% | 88.96% | 67.24% |
| One bit each | 41.94% | 80.27% | 39.06% | 75.68% | 55.66% |
| Full numbers | 69.48% | 94.68% | 68.51% | 85.30% | 67.29% |
| Ignores the push | 0.29% | 31.84% | 0.24% | 0% | 23.05% |
| Only the push | 18.65% | 41.31% | 14.94% | 88.96% | 28.91% |
| Shuffled | 11.43% | 31.69% | 8.74% | 52.98% | 27.88% |
| Keeps going | 0.05% | 1.32% | 0% | 0% | 7.67% |


## Paired error differences

The other method's error minus the learner's, in mrad, ± one standard error. ▼ marks a result significantly worse for the learner, ~ marks inconclusive.

| Bits against | Movement, 0.20 s | Movement, 0.50 s | Effect of the push, 0.20 s | Effect of the push, 0.50 s |
|---|---:|---:|---:|---:|
| Direction only | +48.32 ± 0.91 | +56.72 ± 0.62 | +74.53 ± 0.89 | +77.61 ± 1.49 |
| Same response for all | −0.57 ± 0.11 ▼ | −1.00 ± 0.19 ▼ | −1.79 ± 0.57 ▼ | −2.66 ± 0.52 ▼ |
| One bit each | +22.09 ± 0.62 | +28.31 ± 0.58 | +8.59 ± 0.87 | +8.81 ± 0.95 |
| Full numbers | −0.90 ± 0.23 ▼ | −0.56 ± 0.32 ~ | −1.34 ± 0.53 ▼ | −1.55 ± 0.43 ▼ |
| Ignores the push | +68.60 ± 0.41 | +78.08 ± 0.57 | +178.31 ± 0.93 | +194.24 ± 1.34 |
| Only the push | +83.29 ± 1.50 | +100.44 ± 1.47 | −1.79 ± 0.57 ▼ | −2.66 ± 0.52 ▼ |
| Shuffled | +90.72 ± 1.68 | +107.79 ± 1.63 | +28.58 ± 1.19 | +33.60 ± 1.30 |
| Keeps going | +256.58 ± 4.63 | +633.84 ± 10.13 | +178.31 ± 0.93 | +194.24 ± 1.34 |

On the effect of the push, same response for all and only the push give the same answer by design. So do ignores the push and keeps going.

## All 40 paired success rates

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive.

| | All within 100 mrad, 0.20 s | All within 200 mrad, 0.50 s | Both of these | Push effect within 100 mrad, 0.20 s | All directions right, 0.20 s |
|---|---:|---:|---:|---:|---:|
| Bits − Direction only | +57.86 ± 0.85 | +34.77 ± 1.10 | +58.64 ± 0.94 | +73.88 ± 1.25 | +0.00 ± 0.00 ~ |
| Bits − Same response for all | −2.98 ± 0.77 ▼ | −0.10 ± 0.36 ~ | −3.32 ± 0.79 ▼ | −6.59 ± 0.88 ▼ | +0.83 ± 0.75 ~ |
| Bits − One bit each | +26.81 ± 0.99 | +12.84 ± 0.73 | +28.03 ± 0.98 | +6.69 ± 1.43 | +12.40 ± 1.10 |
| Bits − Full numbers | −0.73 ± 0.79 ~ | −1.56 ± 0.38 ▼ | −1.42 ± 0.88 ~ | −2.93 ± 0.76 ▼ | +0.78 ± 0.87 ~ |
| Bits − Ignores the push | +68.46 ± 0.86 | +61.28 ± 1.33 | +66.85 ± 0.89 | +82.37 ± 1.02 | +45.02 ± 1.54 |
| Bits − Only the push | +50.10 ± 0.89 | +51.81 ± 1.22 | +52.15 ± 0.97 | −6.59 ± 0.88 ▼ | +39.16 ± 0.89 |
| Bits − Shuffled | +57.32 ± 0.86 | +61.43 ± 1.20 | +58.35 ± 0.91 | +29.39 ± 1.53 | +40.19 ± 1.09 |
| Bits − Keeps going | +68.70 ± 0.92 | +91.80 ± 0.72 | +67.09 ± 0.93 | +82.37 ± 1.02 | +60.40 ± 1.25 |

Bits and direction only always predict the same directions by design.

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 new pendulums, 128 per block, 16 separate memories of 4,096 |
| Reviewed code | `87f1c2f80cb534d0751c5b2c9e00933363729ed5` |
| Tests | All 14 passed, none skipped, including CUDA |
| CPU and CUDA smoke comparison | 141,072 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 45 scores were identical and the saved model was reproduced exactly. Block 6 is left for the separate reviewer |
| Evidence check | The audit recomputed every score and all four error tables from the raw predictions in all 16 blocks, without new trials |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, device NVIDIA GeForce RTX 4090 |
| Time | 5.0 s from the start of smoke, 11 s estimated for the full stage |
| Compute, all blocks | 1.72 s wall, 1.71 s CPU |
| Simulation, fitting and scoring, CPU | 1.50 s |
| Searching the memory, CUDA, including transfers | 0.09 s |
| Parity fixture | 0.13 s |
| Peak memory | 60 MiB CUDA reserved, 806 MiB host |

The replay used the same machine and libraries.

## Limits

- The learner predicts two moments, not the path between them. It does not feed its own predictions back in, and it controls nothing.
- Each of the eight distances is a separate middle value, so together they may not describe one possible movement.
- There were only two pushes, of one strength.
- New pendulums came from the same ranges as the memory, so nothing outside its experience was tested.
- The simulator, sensor conversion and full-number comparison use ordinary decimals. Only the learner is integer-only. This run shows no speed or energy advantage.
- The 20%, 100 mrad and 5 mrad limits were chosen for this study.
- No correction was made for multiple comparisons.
