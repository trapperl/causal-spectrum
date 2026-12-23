# 080 · Do shared visual patterns travel better than separate ones?

**Yes. All three required checks passed.** Letting nearby positions share one table raised accuracy on digits moved two pixels from 76.41% to 86.80%. It was also better on normal images and used about half the storage.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Does sharing help on shifted digits?** | Gain over separate tables, two-pixel shifts | +10.39 ± 0.17 points | Supported |
| **Does it keep its accuracy on normal images?** | Lower bound against separate tables above −3 points | +1.13 points | Met |
|  | Gain on normal images, no requirement | +1.45 ± 0.16 points | Supported |
| **Is it smaller?** | Fewer stored bytes than separate tables | 9,543,610 against 18,212,266 | Met |
| **Is it better than the 073 model?** | Gain on two-pixel shifts, no requirement | +22.15 ± 0.24 points | Supported |
|  | Gain on normal images, no requirement | +2.52 ± 0.26 points | Supported |

Gains are percentage points, ± one standard error over 10,000 images. The lower bound is the gain minus two standard errors. Supported means better by more than two standard errors, and adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/080-shared-patterns.md) · [Design](../../binary/NEXT.md)

## What to notice

- **Sharing helped in every view**, including normal images, one-pixel shifts and leaning digits.
- **Nothing was trained on shifted images.** The gain comes only from sharing what is learned between nearby positions.
- **It beat the 073 model everywhere too**, by 2.5 points on normal images and 22.1 on two-pixel shifts.
- **The biggest gains are where the test suits the design.** The four shared positions are two pixels apart, exactly the size of the main shifts. One-pixel shifts do not line up this way, and the gain there was smaller, 3.2 points.
- **It is not shift-proof.** Two-pixel shifts still cost 7.7 points, and 67.45% of images were right in all eleven views.

## The test

The learner is a set of lookup tables. Each table looks at some inputs together and stores whole-number votes for each answer, based on how often that answer followed in training. Votes are added up and the highest total wins. It is the same learner as in 070–078.

The data is MNIST: 60,000 training and 10,000 test images, turned to black and white. No shifted or altered images were used in training. All answers were fixed before the test labels were read.

Each image is read through four grids that start at slightly different places. Each grid is cut into 25 overlapping patches of 4 × 4 samples, two pixels apart.

| Method | What it does |
|---|---|
| Shared | The four grid positions of each patch use one table |
| Separate | The same reads and votes, but each grid position has its own entries |
| 073 | The earlier model with 128 groups of 14 pixels chosen by the learner, rebuilt exactly |

Shared and separate differ only in sharing, so that comparison isolates it. The 073 model reads images differently, so its comparison mixes several changes.

## Scores

| View | Shared | Separate | 073 | Gain over separate | Gain over 073 |
|---|---:|---:|---:|---:|---:|
| Normal | 94.50% | 93.05% | 91.98% | +1.45 ± 0.16 | +2.52 ± 0.26 |
| Up 2 | 83.41% | 70.83% | 60.48% | +12.58 ± 0.35 | +22.93 ± 0.45 |
| Down 2 | 85.79% | 72.01% | 65.22% | +13.78 ± 0.36 | +20.57 ± 0.44 |
| Left 2 | 87.24% | 80.09% | 66.83% | +7.15 ± 0.28 | +20.41 ± 0.46 |
| Right 2 | 90.77% | 82.70% | 66.08% | +8.07 ± 0.30 | +24.69 ± 0.47 |
| Up 1 | 91.62% | 87.82% | 84.82% | +3.80 ± 0.22 | +6.80 ± 0.31 |
| Down 1 | 92.49% | 87.97% | 86.33% | +4.52 ± 0.23 | +6.16 ± 0.31 |
| Left 1 | 92.91% | 90.55% | 88.28% | +2.36 ± 0.19 | +4.63 ± 0.29 |
| Right 1 | 93.79% | 91.68% | 87.78% | +2.11 ± 0.19 | +6.01 ± 0.30 |
| Lean left | 92.91% | 90.93% | 89.16% | +1.98 ± 0.20 | +3.75 ± 0.29 |
| Lean right | 92.79% | 90.97% | 90.01% | +1.82 ± 0.18 | +2.78 ± 0.28 |
| **Average, two-pixel shifts** | 86.80% | 76.41% | 64.65% | +10.39 ± 0.17 | +22.15 ± 0.24 |
| **Average, one-pixel shifts** | 92.70% | 89.50% | 86.80% | +3.20 ± 0.11 | +5.90 ± 0.19 |
| **Average, leaning** | 92.85% | 90.95% | 89.59% | +1.90 ± 0.14 | +3.26 ± 0.22 |
| **Right in all eleven views** | 67.45% | 42.59% | 21.81% | +24.86 ± 0.44 | +45.64 ± 0.52 |

Numbers after a direction are pixels moved. Gains are percentage points. Every gain in this table is supported.

## Size and speed

| | Stored bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| Shared | 9,543,610 | 198,794 | 726.1 ms | 135.5 ms | 764.5 ms | 217.9 ms |
| Separate | 18,212,266 | 379,391 | 600.4 ms | 266.6 ms | 845.7 ms | 198.0 ms |
| 073 | 7,656,682 | 159,394 | 774.5 ms | 185.8 ms | 911.7 ms | 623.3 ms |

Choosing pixels for the 073 model ran on the CPU and took 2.99 s. That is not included above. Prediction times cover all eleven views. Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `5b2699375d326ecc56f8c456fe53cfe3c7ec710e` |
| Tests | All 107 passed, 27 shared, 27 from 073–075, 25 from 076–078 and 28 new, none skipped |
| Smoke check | 990,000 integer votes identical on CPU and GPU, reference digest matched, 59 s estimated for the full stage |
| CPU and GPU comparison | All 3 trained models were identical, and so were all 9,900,000 integer votes in the full run |
| Review | Recomputed the comparisons and decisions from the saved record. It did not repeat the training |
| Seeds | 17999800 for smoke, 18000000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 12.10 s for the full stage, 22 s in all including tests and review |
| Peak memory | 420 MiB CUDA reserved, 1,416 MiB host |
| GPU lock | Held for the whole batch from outside the runner, which does not take it itself |

## Limits

- People supplied the grid, the patches and which positions share a table. The learner did not discover them.
- The main test uses shifts that match the grid spacing, which favors sharing.
- Test images are the same MNIST set used in earlier studies.
- Accuracy is still below common neural networks on MNIST.
- It trained once, so the errors shown do not cover a different training run.
- No neural network was compared.
- No correction was made for multiple comparisons.
