# 076 · Train on shifted digits, test on new shifts

**Yes. Both required checks passed.** Training on digits moved one pixel up, down, left and right raised accuracy on diagonal shifts it never saw from 79.98% to 84.35%. Accuracy on normal images stayed about the same.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Does it help on shifts it never saw?** | Gain on diagonal shifts over 073 | +4.37 ± 0.12 points | Supported |
| **Does it keep its accuracy on normal images?** | Lower bound against 073 above −2 points | −0.33 points | Met |
|  | Gain on normal images over 073, no requirement | −0.09 ± 0.12 points | Inconclusive |
| **Is it the shifts, or just more data?** | Diagonal gain over plain copies, no requirement | +4.04 ± 0.12 points | Supported |
|  | Normal-image gain over plain copies, no requirement | −0.29 ± 0.12 points | **Adverse** |

Gains are percentage points, ± one standard error over 10,000 images, with the four diagonal views averaged per image. The lower bound is the gain minus two standard errors. Supported means better by more than two standard errors, and adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/076-shifted-digits.md) · [Design](../../binary/SCALE-UP.md)

## What to notice

- **The gain comes from the shifts, not from more data.** Five plain copies of each image gained almost nothing on diagonals. Against plain copies the gain was still 4.04 points.
- **The biggest gains were where 073 was weakest**, up left and down right, at about 6 points each.
- **Many more images were right in every view**: 64.72% against 52.22%.
- **Normal images cost a little against plain copies.** Shifted copies were 0.29 points behind plain copies on normal images. That is more than two standard errors. Against 073 the difference was too small to call.
- **It is still far from shift-proof.** Diagonal shifts were 7.5 points below normal images.
- **Cost:** the tables grew from 7.7 to 10.5 MB, and learning took about eight times longer.

## The test

The learner is a set of lookup tables. Each table looks at some inputs together and stores whole-number votes for each answer, based on how often that answer followed in training. Votes are added up and the highest total wins. It is the same learner as in 070–075. This batch asks what happens when it gets more to work with.

The data is MNIST: 60,000 training and 10,000 test images, turned to black and white. The 128 pixel groups the learner chose in 073 were rebuilt and kept fixed. The original model's answers matched 073 exactly.

Each test image was tried in nine views: normal, four straight shifts and four diagonal shifts. All answers were fixed before the test labels were read.

| Method | What it learned from |
|---|---|
| Original (073) | The 60,000 training images |
| Plain copies | Five identical copies of each, 300,000 in all |
| Shifted copies | Each image plus copies moved up, down, left and right, 300,000 in all. No diagonal shifts |

## Scores

| View | Seen in training | Shifted copies | Plain copies | Original (073) | Gain over 073 | Gain over plain copies |
|---|---|---:|---:|---:|---:|---:|
| Normal | yes | 91.89% | 92.18% | 91.98% | −0.09 ± 0.12 | −0.29 ± 0.12 |
| Up | yes | 87.20% | 85.20% | 84.82% | +2.38 ± 0.18 | +2.00 ± 0.18 |
| Down | yes | 88.30% | 86.66% | 86.33% | +1.97 ± 0.18 | +1.64 ± 0.18 |
| Left | yes | 89.69% | 88.51% | 88.28% | +1.41 ± 0.16 | +1.18 ± 0.16 |
| Right | yes | 89.13% | 87.97% | 87.78% | +1.35 ± 0.18 | +1.16 ± 0.17 |
| Up left | no | 82.59% | 76.66% | 76.29% | +6.30 ± 0.27 | +5.93 ± 0.26 |
| Up right | no | 85.31% | 82.87% | 82.64% | +2.67 ± 0.20 | +2.44 ± 0.20 |
| Down left | no | 87.41% | 85.53% | 85.14% | +2.27 ± 0.18 | +1.88 ± 0.18 |
| Down right | no | 82.09% | 76.20% | 75.85% | +6.24 ± 0.26 | +5.89 ± 0.26 |
| Average, straight shifts |  | 88.58% | 87.09% | 86.80% | +1.78 ± 0.09 | +1.49 ± 0.09 |
| Average, diagonal shifts |  | 84.35% | 80.31% | 79.98% | +4.37 ± 0.12 | +4.04 ± 0.12 |
| Right in all nine views |  | 64.72% | 52.82% | 52.22% | +12.50 ± 0.34 | +11.90 ± 0.34 |

Shifts move the image one pixel and fill the gap with blank pixels. "Seen in training" applies only to shifted copies. Gains are percentage points.

## Size and speed

| | Stored bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| Shifted copies | 10,543,738 | 219,541 | 6,020.5 ms | 751.4 ms | 782.7 ms | 463.4 ms |
| Plain copies | 7,656,682 | 159,394 | 5,858.1 ms | 824.2 ms | 750.9 ms | 442.9 ms |
| Original (073) | 7,656,682 | 159,394 | 749.7 ms | 197.3 ms | 750.8 ms | 457.6 ms |

Choosing pixels ran once on the CPU and took 3.14 s. That is not included above. Prediction times cover all nine views. Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `12bb1ea87358a23682df3862cdaee7baac484ae1` |
| Tests | All 79 passed, 27 shared, 27 from 073–075 and 25 new, none skipped |
| Smoke check | 270,000 integer votes identical on CPU and GPU, reference digest matched, 80 s estimated for the full stage |
| CPU and GPU comparison | All 3 trained models were identical, and so were all 2,700,000 integer votes in the full run |
| Review | Recomputed the comparisons and decisions from the saved record. It did not repeat the training |
| Seeds | 17599800 for smoke, 17600000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 23.47 s for the full stage, 36 s in all including tests and review |
| Peak memory | 1,604 MiB CUDA reserved, 2,650 MiB host |
| GPU lock | Held for the whole batch from outside the runner, which does not take it itself |

## Limits

- People chose which shifts to train on. The learner does not work out shifts by itself.
- Only one-pixel shifts were tested.
- Accuracy is still well below common neural networks on MNIST.
- It trained once, so the errors shown do not cover a different training run.
- No neural network was compared.
- No correction was made for multiple comparisons.
