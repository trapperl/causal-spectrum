# 183 · Fresh paired JEPA, residual forecasts over persistence

**Complete: 9 of 9 rounds, 32,912 updates per arm. Neither arm passes the forecast test, and the math-advantage test fails.** The one clear difference: enhanced sound error is lower than reference, with a paired 95% interval that excludes zero. The predeclared advantage test used the match rate, which does not separate the arms. Metrics: [metrics.json](metrics.json).

## Run

| | |
|---|---|
| Pin | `015f89b` |
| Versions | Python 3.12.3, torch 2.16.0+cu132, CUDA 13.2, NumPy 2.3.5, driver 621.47 |
| Split | 1,200 training, 400 development (1,572 captioned in total) |
| Schedule | 512 warm-up + 9 × 3,600 paired updates at batch 32; AdamW 3e-4 → 3e-5 by round |
| Trainable parameters | reference 51,971,008; enhanced 51,985,344 at start, 52,360,512 at the end with 3,043 vectors |
| Supervision | one detached process group, 35,340 s deadline, 16 GiB group host limit sampled each second; exited with code 0, no restart |
| Preflight | CPU suite passed; manifest built and verified twice; decode passed for 1,200 + 400 |
| Elapsed | worker 10,772 s (2 h 59 min); rounds 1,073–1,372 s |
| Throughput | 3.4–4.6 paired steps/s; 138–149 decoded windows/s |
| Peaks | GPU reserved 3.05 GB; host 4.45 GB; supervisor group 4.49 GB |
| Disk | scope 20,585,496,841 bytes before, 21,950,923,815 after, ceiling 25 GB |
| Saves | final 1,365,368,967 bytes; observed 1.355–1.456 GB |
| Reload check | SHA-256 matches; verified CPU restore with weights_only; finite weights and optimizer state; equal cursors; both arms' in-memory forecasts finite and in range on development windows, no retrieval |
| Stop | schedule limit after round 9, status complete |

## Decision at round 9 (400 records)

Pass needs, in both image and sound: match at least +3 points over carry, MSE at least 5% below carry, and MSE below the 16-tick history mean.

| Channel | Method | Match | Match − carry [95%] | MSE | Skill vs carry | Skill vs mean |
|---|---|---|---|---|---|---|
| image | carry | 0.875 | +0.0000 [+0.0000, +0.0000] | 0.0666 | +0.000 | +0.056 |
| image | mean | 0.600 | -0.2750 [-0.3200, -0.2275] | 0.0706 | -0.060 | +0.000 |
| image | reference | 0.873 | -0.0025 [-0.0125, +0.0050] | 0.0652 | +0.020 | +0.075 |
| image | enhanced | 0.870 | -0.0050 [-0.0125, +0.0000] | 0.0651 | +0.023 | +0.078 |
| sound | carry | 0.551 | +0.0000 [+0.0000, +0.0000] | 0.0504 | +0.000 | -0.357 |
| sound | mean | 0.464 | -0.0875 [-0.1526, -0.0275] | 0.0371 | +0.263 | +0.000 |
| sound | reference | 0.549 | -0.0025 [-0.0150, +0.0100] | 0.0505 | -0.002 | -0.360 |
| sound | enhanced | 0.559 | +0.0075 [-0.0150, +0.0300] | 0.0490 | +0.026 | -0.322 |

- **Forecast pass:** reference False, enhanced False. Both arms improve image MSE by only about 2% over carry, and both stay 32–36% worse than the history mean on sound. Neither arm comes close to the +3 point match bar. The largest margin is enhanced sound at +0.75 points, with an interval that includes zero.
- **Math advantage (predeclared):** False. Enhanced minus reference mean AV match +0.0037, 95% [-0.0088, +0.0163].
- **Image, enhanced − reference:** match -0.0025 [-0.0150, +0.0075]; MSE -0.00017 [-0.0005, +0.0002].
- **Sound, enhanced − reference:** match +0.0100 [-0.0100, +0.0300]; MSE -0.00141 [-0.0020, -0.0009].
- Sound MSE is the only paired difference whose interval excludes zero: enhanced 0.0490 vs reference 0.0505, about 2.8% lower. That is a descriptive result for one seed. It is not the predeclared claim.

## Curves by round, development

| Round | Image MSE ref / enh | Sound MSE ref / enh | Image match ref / enh | Sound match ref / enh | Latent total ref / enh | Latent sound ref / enh | LR |
|---|---|---|---|---|---|---|---|
| 1 | 0.0669 / 0.0670 | 0.0508 / 0.0495 | 0.875 / 0.875 | 0.541 / 0.554 | 0.593 / 0.605 | 0.774 / 0.798 | 3.00e-04 |
| 2 | 0.0671 / 0.0675 | 0.0505 / 0.0500 | 0.875 / 0.873 | 0.559 / 0.556 | 0.652 / 0.607 | 0.871 / 0.782 | 2.90e-04 |
| 3 | 0.0666 / 0.0670 | 0.0505 / 0.0499 | 0.877 / 0.875 | 0.541 / 0.559 | 0.659 / 0.585 | 0.907 / 0.734 | 2.60e-04 |
| 4 | 0.0668 / 0.0676 | 0.0503 / 0.0492 | 0.870 / 0.873 | 0.554 / 0.566 | 0.665 / 0.586 | 0.904 / 0.717 | 2.17e-04 |
| 5 | 0.0664 / 0.0665 | 0.0507 / 0.0491 | 0.868 / 0.873 | 0.549 / 0.579 | 0.632 / 0.600 | 0.865 / 0.709 | 1.65e-04 |
| 6 | 0.0658 / 0.0661 | 0.0501 / 0.0491 | 0.877 / 0.877 | 0.554 / 0.564 | 0.644 / 0.586 | 0.871 / 0.716 | 1.13e-04 |
| 7 | 0.0656 / 0.0655 | 0.0504 / 0.0489 | 0.873 / 0.870 | 0.554 / 0.556 | 0.646 / 0.592 | 0.848 / 0.722 | 6.95e-05 |
| 8 | 0.0653 / 0.0653 | 0.0505 / 0.0494 | 0.875 / 0.873 | 0.549 / 0.559 | 0.642 / 0.606 | 0.841 / 0.755 | 4.03e-05 |
| 9 | 0.0652 / 0.0651 | 0.0505 / 0.0490 | 0.873 / 0.870 | 0.549 / 0.559 | 0.636 / 0.602 | 0.844 / 0.753 | 3.00e-05 |

Carry is fixed: image MSE 0.0666, match 0.875; sound MSE 0.0504, match 0.551. History mean: image 0.0706 / 0.600; sound 0.0371 / 0.464.

Latent diagnostics at round 9 (enhanced / reference): image loss 0.149 / 0.148, sound loss 0.753 / 0.844, caption loss 0.906 / 0.918. Latent image match vs carry: enhanced 0.753 vs 0.775, reference 0.805 vs 0.815. Caption targets were available on 398 of 400 development records. Captions were not an AV input.

## Growth and math, enhanced arm

| Round | Live roles | Live vectors | Added | Unfunded | Prior cohort gradient / nonzero | Compounds | Depth | Compound reads | Correction reads | Rejected | Revoked | Refused |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 105 | 112 | 112 | 0 | 0 / 0 of 0 | 0 | 1 | 0 | 0 | 169 | 0 | 0 |
| 2 | 260 | 512 | 400 | 0 | 112 / 112 of 112 | 63 | 2 | 0 | 3,225,600 | 259 | 0 | 0 |
| 3 | 435 | 849 | 337 | 0 | 400 / 400 of 400 | 93 | 3 | 1,814,400 | 14,745,600 | 238 | 0 | 0 |
| 4 | 619 | 1,212 | 363 | 0 | 337 / 337 of 337 | 102 | 4 | 4,492,800 | 24,451,200 | 237 | 0 | 0 |
| 5 | 846 | 1,667 | 455 | 0 | 363 / 363 of 363 | 112 | 5 | 7,430,400 | 34,905,600 | 190 | 0 | 0 |
| 6 | 1,034 | 2,044 | 377 | 0 | 455 / 455 of 455 | 115 | 6 | 10,656,000 | 48,009,600 | 232 | 0 | 0 |
| 7 | 1,235 | 2,450 | 406 | 0 | 377 / 377 of 377 | 108 | 7 | 13,968,000 | 58,867,200 | 222 | 0 | 0 |
| 8 | 1,402 | 2,788 | 338 | 0 | 406 / 406 of 406 | 90 | 8 | 17,078,400 | 70,560,000 | 248 | 0 | 0 |
| 9 | 1,533 | 3,043 | 255 | 0 | 338 / 338 of 338 | 89 | 9 | 19,670,400 | 80,294,400 | 283 | 0 | 0 |

- Every vector offer was funded in every round. Every earlier cohort received a gradient and became nonzero. The round-9 cohort of 255 vectors has no following round and is unevaluated.
- 3,043 of 9,216 vector slots were used. Products 0, quotients 0, retired 0.
- 1/2/4/8 noise rule: 601 panels completed, 0 positives, 0 promoted, 0 passes, 0 abstentions; 20 tables still need positives. **It authorized no alias in this run.**
- Mechanisms are as listed in [A139](../../desk/183.md#growth-limit-and-math-in-the-comparison). This is finite evidence from passive histories, and it makes no claim about actions.

Scope: aggregates only. No paths, IDs, media, captions, examples, weights, checkpoints, manifests or logs are published.
