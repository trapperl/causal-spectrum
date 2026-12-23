# 070 · Recognize handwritten digits

**Yes. Every planned check passed, including the stretch goal.** After learning from 60,000 handwritten digits, the learner got 91.34% of 10,000 new ones right. The best simple method got 81.65%.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Does it recognize digits well?** | At least 85% right | 91.34% | Met |
|  | Stretch goal, at least 90% right | 91.34% | Met |
| **Is it better than simpler methods?** | Gain over separate pixels | +53.74 ± 0.50 points | Supported |
|  | Gain over shuffled | +78.44 ± 0.41 points | Supported |
|  | Gain over average digit | +9.69 ± 0.33 points | Supported |

Gains are the difference in images right, in percentage points, ± one standard error over the 10,000 test images. Supported means better by more than two standard errors.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/070-mnist.md) · [Design](../../binary/SHARED.md)

## What to notice

- **Looking at pixels together is what works.** Looking at the same pixels one at a time gave 37.60%.
- **5 was the hardest digit**, with 81.5% right. 1 was the easiest, with 99.3%.
- **The most common mistake** was calling a 5 a 3, 83 times. Next was calling a 7 a 1, 50 times.
- **The simple method still won sometimes.** On 101 images, average digit was right and pixel groups were wrong. The reverse happened on 1,070.
- **The tables take 12.1 MB.** Learning took 0.27 s on the GPU.

## The test

The learner is a set of lookup tables. Each table looks at a fixed group of inputs, and stores whole-number votes for each answer based on how often that answer followed in training. Votes from all tables are added up and the highest total wins. The same code is used for digits in 070, text in 071 and sand in 072, but each task learns its own tables. People chose which inputs go together.

Here the input is a 28 × 28 picture with every pixel turned to black or white, and the answer is a digit from 0 to 9. This is MNIST, a standard public set, with its usual split of 60,000 training and 10,000 test images. All answers were fixed before the test labels were used.

| Method | What it uses |
|---|---|
| Pixel groups | 145 tables: 81 small 4 × 4 squares, and 64 sets of 18 pixels scattered at random over the center |
| Separate pixels | 784 tables, one for each pixel |
| Shuffled | Same tables as pixel groups, learned from mixed-up labels |
| Average digit | Picks the digit whose average training picture is closest |

## Scores

| | Right | Out of |
|---|---:|---:|
| Pixel groups | 91.34% | 9,134 of 10,000 |
| Average digit | 81.65% | 8,165 of 10,000 |
| Separate pixels | 37.60% | 3,760 of 10,000 |
| Shuffled | 12.90% | 1,290 of 10,000 |

**Images where only one method was right**

| Compared with | Only pixel groups right | Only the other method right |
|---|---:|---:|
| Separate pixels | 5,395 | 21 |
| Shuffled | 7,856 | 12 |
| Average digit | 1,070 | 101 |

**What each method answered.** Rows are the real digit, columns are the answer.

Pixel groups

| Real | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Right |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0** | 958 | 1 | 0 | 1 | 0 | 1 | 12 | 2 | 5 | 0 | 97.76% |
| **1** | 0 | 1,127 | 2 | 2 | 0 | 0 | 4 | 0 | 0 | 0 | 99.30% |
| **2** | 19 | 27 | 925 | 7 | 7 | 0 | 4 | 24 | 19 | 0 | 89.63% |
| **3** | 5 | 19 | 10 | 937 | 0 | 3 | 1 | 19 | 12 | 4 | 92.77% |
| **4** | 1 | 29 | 3 | 0 | 888 | 0 | 14 | 5 | 2 | 40 | 90.43% |
| **5** | 11 | 20 | 1 | 83 | 5 | 727 | 19 | 9 | 10 | 7 | 81.50% |
| **6** | 12 | 10 | 0 | 0 | 2 | 7 | 927 | 0 | 0 | 0 | 96.76% |
| **7** | 2 | 50 | 13 | 4 | 6 | 0 | 0 | 929 | 1 | 23 | 90.37% |
| **8** | 18 | 33 | 6 | 41 | 6 | 8 | 7 | 16 | 827 | 12 | 84.91% |
| **9** | 15 | 22 | 2 | 13 | 13 | 1 | 4 | 47 | 3 | 889 | 88.11% |

Average digit

| Real | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Right |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0** | 859 | 0 | 7 | 2 | 3 | 68 | 31 | 1 | 9 | 0 | 87.65% |
| **1** | 0 | 1,091 | 12 | 3 | 1 | 8 | 3 | 0 | 17 | 0 | 96.12% |
| **2** | 21 | 70 | 769 | 43 | 33 | 5 | 20 | 17 | 51 | 3 | 74.52% |
| **3** | 5 | 23 | 27 | 818 | 1 | 49 | 6 | 15 | 53 | 13 | 80.99% |
| **4** | 1 | 20 | 3 | 0 | 807 | 3 | 19 | 1 | 7 | 121 | 82.18% |
| **5** | 11 | 62 | 4 | 120 | 26 | 601 | 26 | 9 | 17 | 16 | 67.38% |
| **6** | 21 | 26 | 23 | 0 | 29 | 34 | 823 | 0 | 2 | 0 | 85.91% |
| **7** | 2 | 59 | 23 | 2 | 17 | 3 | 0 | 857 | 12 | 53 | 83.37% |
| **8** | 15 | 40 | 11 | 82 | 13 | 32 | 13 | 8 | 723 | 37 | 74.23% |
| **9** | 14 | 20 | 10 | 9 | 82 | 12 | 1 | 30 | 14 | 817 | 80.97% |

Separate pixels

| Real | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Right |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0** | 811 | 157 | 0 | 2 | 0 | 0 | 5 | 5 | 0 | 0 | 82.76% |
| **1** | 0 | 1,135 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100.00% |
| **2** | 42 | 658 | 301 | 15 | 0 | 0 | 6 | 10 | 0 | 0 | 29.17% |
| **3** | 6 | 613 | 2 | 373 | 0 | 0 | 0 | 16 | 0 | 0 | 36.93% |
| **4** | 32 | 778 | 2 | 2 | 55 | 0 | 2 | 109 | 0 | 2 | 5.60% |
| **5** | 36 | 715 | 2 | 115 | 0 | 0 | 2 | 21 | 0 | 1 | 0.00% |
| **6** | 85 | 480 | 5 | 1 | 0 | 0 | 387 | 0 | 0 | 0 | 40.40% |
| **7** | 1 | 367 | 0 | 1 | 0 | 0 | 0 | 659 | 0 | 0 | 64.11% |
| **8** | 47 | 843 | 3 | 38 | 0 | 0 | 3 | 29 | 11 | 0 | 1.13% |
| **9** | 26 | 672 | 2 | 5 | 0 | 0 | 0 | 276 | 0 | 28 | 2.78% |

Shuffled

| Real | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Right |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0** | 15 | 810 | 7 | 55 | 4 | 1 | 7 | 63 | 10 | 8 | 1.53% |
| **1** | 0 | 1,126 | 0 | 1 | 0 | 0 | 0 | 8 | 0 | 0 | 99.21% |
| **2** | 5 | 896 | 26 | 29 | 7 | 1 | 5 | 44 | 5 | 14 | 2.52% |
| **3** | 4 | 917 | 1 | 28 | 4 | 0 | 3 | 37 | 4 | 12 | 2.77% |
| **4** | 3 | 860 | 4 | 16 | 1 | 0 | 2 | 93 | 0 | 3 | 0.10% |
| **5** | 2 | 826 | 2 | 14 | 3 | 0 | 3 | 42 | 0 | 0 | 0.00% |
| **6** | 3 | 887 | 10 | 20 | 0 | 1 | 8 | 20 | 2 | 7 | 0.84% |
| **7** | 3 | 908 | 5 | 24 | 1 | 0 | 3 | 83 | 0 | 1 | 8.07% |
| **8** | 0 | 848 | 0 | 17 | 3 | 0 | 1 | 101 | 3 | 1 | 0.31% |
| **9** | 2 | 942 | 3 | 13 | 1 | 0 | 2 | 46 | 0 | 0 | 0.00% |

## Size and speed

| | Stored tables, bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| Pixel groups | 12,062,888 | 251,182 | 968.5 ms | 265.9 ms | 85.5 ms | 64.7 ms |
| Separate pixels | 78,016 | 1,460 | 2,972.0 ms | 502.5 ms | 142.5 ms | 88.9 ms |
| Shuffled | 12,062,888 | 251,182 | 991.3 ms | 284.3 ms | 85.5 ms | 63.5 ms |

Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `a9b531222386200ef1ef38e1552000eaaa9e6a4b` |
| Tests | All 27 passed, none skipped, including CUDA |
| Smoke check | 4,800 integer votes identical on CPU and GPU, reference digest matched, 128 s estimated for the full stage |
| CPU and GPU comparison | All 3 trained models were identical, and so were all 300,000 integer votes in the full run |
| Review | Recomputed the main comparisons and decisions from the saved counts. It did not repeat the training |
| Seeds | 16899800 for smoke, 16900000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 6.92 s for the full stage, 15 s in all including tests and review |
| Peak memory | 756 MiB CUDA reserved, 1,408 MiB host |
| GPU sharing | This runner does not take the project's GPU lock itself. No other project job was running |

## Limits

- **This is well below the best known MNIST results.** Common neural networks score above 98%. None was run here.
- MNIST is an easy, clean set of small centered digits. This does not show that the learner can handle ordinary photos.
- People chose the pixel groups and the black-and-white cutoff.
- It trained once, so the errors shown cover the test images but not a different choice of random groups.
- The 85% and 90% goals were chosen for this study.
- No correction was made for multiple comparisons.
