# 073 · Let the learner choose its own pixels

**Yes. Every required check passed.** Choosing its own pixels, the learner got 91.98% of 10,000 new digits right. The hand-made groups from 070 got 91.34%. It did worse than them when the images were shifted by one pixel.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Does it recognize digits well?** | At least 90% right | 91.98% | Met |
| **Do its choices matter?** | Gain over random pixels | +6.74 ± 0.30 points | Supported |
| **Can it replace the hand-made groups?** | Lower bound against 070 above −3 points | +0.18 points | Met |
|  | Gain over 070, no requirement | +0.64 ± 0.23 points | Supported |
| **Does it cope with shifted images?** | Shifted images, against 070, no requirement | −2.20 ± 0.27 points | **Adverse** |

Gains are percentage points, ± one standard error over 10,000 images. The lower bound is the gain minus two standard errors. Supported means better by more than two standard errors, and adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/073-byte-digits.md) · [Design](../../binary/LAGS.md)

## What to notice

- **Its choices matter.** The same number of random pixels from the same pools got 85.24%.
- **It is slightly better than the hand-made groups, and smaller.** It gained 0.64 points and uses 7.7 MB instead of 12.1 MB.
- **It is more fragile.** Moving every image one pixel to the right cost it 4.20 points. The hand-made groups lost 1.36 and came out ahead.
- **It has some idea when it is unsure.** Skipping the least certain 10% cut its error rate from 8.02% to 3.81%.
- **Disputed labels explain little.** It disagreed with the official label on 12 of the 15 questioned images, out of 802 disagreements in all.

## The test

The learner is a set of lookup tables. Each table looks at some inputs together and stores whole-number votes for each answer, based on how often that answer followed in training. Votes are added up and the highest total wins.

In 070–072 people chose which inputs to look at. **Here the learner chooses.** It starts with nothing and adds one input at a time, each time taking the one that best sorts the training examples by their answer. Each search looks at no more than 8,192 training examples. The tables are then built from all of them.

The data is MNIST, 60,000 training and 10,000 test images turned to black and white. The 784 pixels are shuffled into 16 pools of 49, eight times over. From each pool the learner picks 14 pixels, giving 128 tables. All answers were fixed before the test labels were read.

| Method | What it uses |
|---|---|
| Learned pixels | 128 tables of 14 pixels, chosen by the learner |
| Random pixels | 128 tables of 14 pixels, picked at random from the same pools |
| Hand-made groups | The 145 tables from 070. Its answers matched the 070 run exactly |

## Scores

| | Right | Right on shifted images | Drop from the shift | Loss, bits |
|---|---:|---:|---:|---:|
| Learned pixels | 91.98% | 87.78% | 4.20 points | 1.202 |
| Hand-made groups | 91.34% | 89.98% | 1.36 points | 1.916 |
| Random pixels | 85.24% | 84.13% | 1.11 points | 2.026 |

Lower loss is better. Shifted images are the same test images moved one pixel to the right.

**Images where only one method was right**

| Compared with | Images | Only learned pixels right | Only the other right | Gain, points | Outcome |
|---|---|---:|---:|---:|---|
| Random pixels | original | 810 | 136 | +6.74 ± 0.30 | Supported |
| Hand-made groups | original | 294 | 230 | +0.64 ± 0.23 | Supported |
| Random pixels | shifted | 709 | 344 | +3.65 ± 0.32 | Supported |
| Hand-made groups | shifted | 256 | 476 | −2.20 ± 0.27 | **Adverse** |

**Error rate when it may skip its least certain images**

| | Answers all | Answers 99% | Answers 90% |
|---|---:|---:|---:|
| Learned pixels | 8.02% | 7.58% | 3.81% |
| Hand-made groups | 8.66% | 8.26% | 4.56% |
| Random pixels | 14.76% | 14.35% | 10.41% |

**Images whose official label others have questioned.** A published review raised concerns about 15 of the test labels. This table counts how many of them each method answered differently from the official label.

| | Reviewers preferred another digit | Neither digit fit | Reviewers split | Total |
|---|---:|---:|---:|---:|
| Images | 10 | 3 | 2 | 15 |
| Learned pixels | 7 | 3 | 2 | 12 |
| Hand-made groups | 8 | 2 | 2 | 12 |
| Random pixels | 9 | 2 | 2 | 13 |

This does not show that a method was right. No label was changed and no image was removed.

## Size and speed

| | Stored bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| Learned pixels | 7,656,682 | 159,394 | 767.2 ms | 198.2 ms | 167.0 ms | 97.9 ms |
| Hand-made groups | 12,064,466 | 251,182 | 979.2 ms | 297.4 ms | 170.8 ms | 140.3 ms |
| Random pixels | 1,944,862 | 40,389 | 979.0 ms | 296.6 ms | 125.9 ms | 115.6 ms |

Choosing positions ran on the CPU and took 2.99 s for all 128 searches. That is not included above. Prediction times cover both the original and shifted images. Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `cfde760518cada7b43892b2575b57b696c3087a3` |
| Tests | All 54 passed, 27 shared and 27 new, none skipped |
| Smoke check | 60,000 integer votes identical on CPU and GPU, reference digest matched, 52 s estimated for the full stage |
| CPU and GPU comparison | All 3 trained models were identical, and so were all 600,000 integer votes in the full run |
| Review | Recomputed the comparisons and decisions from the saved record. It did not repeat the training |
| Seeds | 17299800 for smoke, 17300000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 9.01 s for the full stage, 20 s in all including tests and review |
| Peak memory | 1,022 MiB CUDA reserved, 1,531 MiB host |
| GPU lock | Held for the whole batch from outside the runner, which does not take it itself |

## Limits

- People still chose the pool size, the number of pixels per table and the number of tables.
- Learned pixels and hand-made groups differ in number and size of tables, so the gain is not only about which pixels were chosen.
- Accuracy of 92% is well below common neural networks on MNIST, which score above 98%.
- Only one kind of shift was tried.
- The certainty ranking is not a calibrated probability.
- It trained once, so the errors shown do not cover a different training run.
- No neural network was compared.
- No correction was made for multiple comparisons.
