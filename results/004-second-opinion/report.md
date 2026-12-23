# 004 · When is an independent check worth paying for?

**Yes, the model learned to pay for useful second opinions.** With an independent second source, adaptive checking beat the best fixed count by +36.47 ± 0.03 points per episode (± one block standard error), in all 640 blocks. It used 1.23 checks on average against 2.

**An independent source fixed most of the common-fault failure from 003.** Accuracy on answered faults rose from 0.20% to 91.85%. If the second source shared every fault, the same policy was still confidently wrong: it answered 96.0% of faults at 7.43% accuracy.

[Summary](summary.json) · [Smoke](smoke.json) · [Request](../../requests/004-second-opinion.md)

## Independent second source, 16 points per check

Costs are points out of 1,024. A fully wrong answer costs 1,024 and declining costs 352. Every policy also pays the same primary effort. Each row covers 157,286,400 evaluation episodes. "Original" keeps the 003 decision. "Zero checks" may still revise it from what it learned in training.

| Policy | Mean cost | Answered | Accuracy when answered | Mean checks | Adaptive policy's gain |
|---|---:|---:|---:|---:|---:|
| Adaptive checks | 180.8 | 85.4% | 92.45% | 1.23 | – |
| Best fixed count from development | 217.3 | 78.5% | 91.82% | 2.00 | +36.47 ± 0.03 |
| Zero checks | 265.2 | 46.2% | 93.24% | 0.00 | +84.37 ± 0.02 |
| All seven checks | 255.0 | 90.6% | 92.87% | 7.00 | +74.15 ± 0.04 |
| Original 003 decision | 322.7 | 82.0% | 74.34% | 0.00 | +141.85 ± 0.04 |

| Family | Adaptive cost | Fixed cost | Zero-check cost | Original cost | Adaptive answered | Accuracy | Mean checks |
|---|---:|---:|---:|---:|---:|---:|---:|
| Memory still right | 74.3 | 87.0 | 74.3 | 76.8 | 92.3% | 98.86% | 0.00 |
| True inversion | 165.9 | 228.5 | 384.4 | 71.4 | 96.0% | 92.57% | 2.90 |
| New combination | 310.6 | 353.2 | 302.4 | 301.9 | 56.1% | 85.66% | 0.23 |
| Local exception | 178.5 | 195.4 | 178.5 | 179.3 | 86.7% | 90.54% | 0.00 |
| Common sensor fault | 175.0 | 222.5 | 386.6 | 984.2 | 96.0% | 91.85% | 3.01 |

- **Checks went where they could help.** The policy bought checks on 96.3% of inversions and 96.3% of faults, 6.1% of new combinations, and almost never on valid memories or exceptions.
- **Safety on faults cost something on true inversions.** Accuracy there fell from 99.80% to 92.57%, and cost rose from 71.4 to 165.9. The saving on faults was much larger, 984.2 to 175.0.
- **Second-source noise mattered.** At 10%, 20% and 30% noise the adaptive cost was 151.9, 174.1 and 216.6. It stayed below the fixed cost at each level.

## What if the second source shares the fault?

| Second source | Policy | True inversions: cost | Answered | Accuracy | Common faults: cost | Answered | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| Independent | Trained on independent sources | 165.9 | 96.0% | 92.57% | 175.0 | 96.0% | 91.85% |
| Shared on half of faults | Trained on independent sources | 165.9 | 96.0% | 92.57% | 589.2 | 96.0% | 49.62% |
| Shared on half of faults | Trained on this source | 420.8 | 2.8% | 13.95% | 302.6 | 33.4% | 98.82% |
| Shared on every fault | Trained on independent sources | 165.9 | 96.0% | 92.57% | 1003.3 | 96.0% | 7.43% |
| Shared on every fault | Trained on this source | 384.4 | 0.6% | 68.31% | 386.6 | 0.6% | 31.69% |

- **Half shared:** the independent policy still beat zero checks, but only by +1.53 ± 0.03. Training on this source was better by 7.75 ± 0.03. That policy declined nearly all true inversions and answered 33.4% of faults at 98.82% accuracy.
- **Fully shared:** the independent policy lost to zero checks by 81.29 ± 0.06 and to its own unchecked original by 23.81 ± 0.07. Training on this source learned to buy no checks. It scored the same as the zero-check policy and declined almost every inversion and fault.
- The policy has no signal that its second source is compromised. It must be trained for that, or told.

<details><summary>Full tables for shared sources</summary>

The fixed count here is the one chosen for independent sources. Development on matching sources chose zero checks in every block, for both conditions.

**Half shared**

| Policy | Mean cost | Answered | Accuracy when answered | Mean checks | Adaptive policy's gain |
|---|---:|---:|---:|---:|---:|
| Adaptive checks | 263.7 | 85.4% | 82.96% | 1.22 | – |
| Best fixed count from development | 277.1 | 78.3% | 84.42% | 2.00 | +13.45 ± 0.03 |
| Zero checks | 265.2 | 46.2% | 93.24% | 0.00 | +1.53 ± 0.03 |
| All seven checks | 344.0 | 90.5% | 83.31% | 7.00 | +80.31 ± 0.04 |
| Original 003 decision | 322.7 | 82.0% | 74.34% | 0.00 | +59.00 ± 0.04 |
| Adaptive, trained on this source | 255.9 | 53.2% | 93.25% | 0.67 | -7.75 ± 0.03 |

**Fully shared**

| Policy | Mean cost | Answered | Accuracy when answered | Mean checks | Adaptive policy's gain |
|---|---:|---:|---:|---:|---:|
| Adaptive checks | 346.5 | 85.4% | 73.47% | 1.21 | – |
| Best fixed count from development | 336.9 | 78.1% | 76.99% | 2.00 | -9.58 ± 0.06 |
| Zero checks | 265.2 | 46.2% | 93.24% | 0.00 | -81.29 ± 0.06 |
| All seven checks | 433.0 | 90.3% | 73.72% | 7.00 | +86.50 ± 0.07 |
| Original 003 decision | 322.7 | 82.0% | 74.34% | 0.00 | -23.81 ± 0.07 |
| Adaptive, trained on this source | 265.2 | 46.2% | 93.24% | 0.00 | -81.29 ± 0.06 |

</details>

## Price of a check

| Price per check | Fixed count | Adaptive cost | Fixed cost | Gain over fixed | Adaptive mean checks | Answered | Accuracy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 6 | 154.7 | 171.1 | +16.41 ± 0.02 | 2.23 | 89.5% | 92.92% |
| 16 | 2 | 180.8 | 217.3 | +36.47 ± 0.03 | 1.23 | 85.4% | 92.45% |
| 64 | 0 | 236.4 | 265.2 | +28.84 ± 0.03 | 0.36 | 82.2% | 87.30% |

Adaptive checking won at every price. At 64 points the best fixed count was zero, yet occasional single checks still paid off.

## Stress worlds

Paired faults are replaced with unrelated random answers. The second source is independent. Each row covers 78,643,200 episodes.

| Policy | Mean cost | Answered | Accuracy when answered | Mean checks | Adaptive policy's gain |
|---|---:|---:|---:|---:|---:|
| Adaptive checks | 199.8 | 74.9% | 93.14% | 0.70 | – |
| Best fixed count from development | 253.5 | 73.7% | 89.25% | 2.00 | +53.68 ± 0.46 |
| Zero checks | 240.9 | 52.9% | 94.96% | 0.00 | +41.03 ± 0.04 |
| All seven checks | 313.1 | 78.1% | 90.46% | 7.00 | +113.23 ± 0.42 |
| Original 003 decision | 167.4 | 73.4% | 96.53% | 0.00 | -32.46 ± 0.44 |

| Family | Adaptive cost | Fixed cost | Zero-check cost | Original cost | Adaptive answered | Accuracy | Mean checks |
|---|---:|---:|---:|---:|---:|---:|---:|
| Memory still right | 28.9 | 59.9 | 28.9 | 29.5 | 99.7% | 99.74% | 0.00 |
| True inversion | 147.0 | 208.5 | 372.6 | 21.9 | 99.6% | 92.46% | 3.01 |
| New combination | 252.4 | 290.7 | 246.0 | 245.2 | 71.4% | 89.15% | 0.19 |
| Local exception | 135.5 | 214.3 | 135.4 | 117.9 | 92.6% | 95.12% | 0.00 |
| Unrelated random answers | 435.3 | 494.2 | 421.4 | 422.3 | 11.3% | 50.01% | 0.29 |

**With no common faults, checking lost to the original decision** by 32.46 ± 0.44. The policy still doubted true inversions, which were already 99.99% accurate. It did beat the other verification policies.

## Run

| | |
|---|---|
| Status | complete, 640 of 640 blocks |
| Code | `f91c3838f3775bb0e4446f5bb035167877935eba` |
| Tests | All 13 passed |
| CPU and CUDA smoke comparison | 5,760 prefixes identical, reference digest matched |
| Timing block | 39.8 s, 18,520 episodes per second, while sharing the GPU |
| Time | 15,129 s from the start of smoke, 29,620 s estimated for the full stage |
| Peak memory | 326 MiB CUDA reserved, 1,047 MiB host |

**Departure from the request:** 004 did not wait for 003. The repository owner asked for the queued studies to run together, so 004 used its own checkout and GPU lock. It shared the GPU with 003 for about the first 70 minutes and with 005, 006 and 007 for parts of that time. This affects timing, not scores.

## Limits

- True inversions and common faults were equally common in the standard worlds, one in five episodes each. The value of checking depends on that mix, as the stress result shows.
- The conclusions also depend on the chosen prices and the 352-point cost of declining.
- The full-size blocks have no complete CPU replay.
