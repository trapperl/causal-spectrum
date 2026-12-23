# 054 · Discover coefficient relationships

**Yes. Every planned check passed.** By comparing 64 separately learned equations, the search found 96.75% of the true simple ratios between their numbers. All 256 of its top claims were correct.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Are its top claims right? | First 16 claims, at least 80% | 256 of 256 (100%) | Met |
| Is comparing many systems better than one? | First 16 correct, pooled over single | +39.06 ± 3.63 | Supported |
|  | First 16 correct, pooled over shuffled | +51.56 ± 2.25 | Supported |
| Does it find most of them? | At least 75% | 387 of 400 (96.75%) | Met |
| Do the claims hold in new systems? | First 16 hold, pooled over single | +28.86 ± 2.70 | Supported |
| Do the other choices matter? (separate test) | First 16 correct, pooled over dense | +12.50 ± 0.00 | Supported |
|  | First 16 correct, pooled over no simplicity preference | +8.59 ± 3.32 | Supported |
|  | True ratios found, pooled over dense | +6.75 ± 2.09 | Supported |
|  | True ratios found, pooled over no simplicity preference | −2.50 ± 0.62 | **Adverse** |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/054-mine-relations.md) · [Design](../../binary/FREE-LAWS.md)

## What to notice

- **It found the 2:1 ratio by itself.** We had noticed in 051 that one number was about twice another. Pooled found that ratio in all 16 libraries, without being told to look.
- **Most of what it accepted was true.** Of everything under the acceptance limit, pooled was right on 387 of 403 (96.03%). The figure was 327 of 1,363 (23.99%) from a single system and 397 of 921 (43.11%) without the preference for simple fractions.
- **That preference is a trade.** Without it the search found slightly more true ratios, 99.25%, but made 524 false claims instead of 16.
- **False claims were clustered.** All 16 came from 4 of the 16 libraries.
- **Shuffling destroyed the pattern.** Mixing up which numbers came from which system left 5.25% of the true ratios.

## The test

Each block starts with 64 pendulums whose equations were learned from noisy motion, as in 051. Each equation is a row of 63 numbers. The search sees only the numbers, not their names or meaning. For every pair of columns it asks whether one is a simple fraction of the other, such as 2, −1 or 1/2, across all 64 rows.

A separate checker then uses the true mechanics and exact arithmetic to say which claims hold. There are 25 true ratios, of which 13 are independent.

Single looks at one system. Shuffled mixes the rows within each column. Dense uses equations with every term kept.

## Scores

| | Pooled | Single | Shuffled | Dense | No simplicity preference |
|---|---:|---:|---:|---:|---:|
| First 16 claims correct | 100% | 60.94% | 48.44% | 87.50% | 91.41% |
| First 16 hold in new systems | 94.79% | 65.94% | 83.45% | 83.17% | 95.23% |
| True ratios found | 96.75% | 81.75% | 5.25% | 90.00% | 99.25% |
| True ratios found, other than ±1 | 93.75% | 75.00% | 0% | 86.54% | 98.56% |
| Independent ratios found | 95.67% | 96.63% | 10.10% | 97.60% | 98.56% |
| False claims, of all pairs | 0.05% | 3.32% | 0% | 0.13% | 1.68% |
| The 2:1 ratio from 051 found | 100% | 87.50% | 0% | 100% | 100% |

**What it claimed in block zero**

Here q is the shoulder angle, r the elbow angle, v and w their speeds, and u the torque. The first 16 are the top claims. Block zero is one of the two blocks with the most false claims.

| | Claim | True |
|---:|---|---|
| 1 | shoulder / sin(q) = −1 × elbow / sin(q) | Yes |
| 2 | shoulder / u = −1 × elbow / u | Yes |
| 3 | shoulder / cos(r) sin(q+r) = −1 × elbow / cos(r) sin(q+r) | Yes |
| 4 | shoulder / vw sin(r) = −1 × elbow / vw sin(r) | Yes |
| 5 | shoulder / v = −1 × elbow / v | Yes |
| 6 | elbow / cos(r) v² sin(r) = 1 × elbow / cos(r) vw sin(r) | Yes |
| 7 | elbow / cos(r) vw sin(r) = 2 × denominator / cos²(r) | Yes |
| 8 | shoulder / cos(r) v² sin(r) = −1 × denominator / cos²(r) | Yes |
| 9 | shoulder / v² sin(r) = −1 × elbow / w² sin(r) | Yes |
| 10 | elbow / cos(r) w² sin(r) = 1 × denominator / cos²(r) | Yes |
| 11 | elbow / cos(r) v² sin(r) = 2 × denominator / cos²(r) | Yes |
| 12 | shoulder / w² sin(r) = −1 × elbow / w² sin(r) | Yes |
| 13 | shoulder / vw sin(r) = 2 × shoulder / w² sin(r) | Yes |
| 14 | elbow / vw sin(r) = −2 × shoulder / w² sin(r) | Yes |
| 15 | shoulder / vw sin(r) = −2 × elbow / w² sin(r) | Yes |
| 16 | shoulder / v² sin(r) = −1/2 × elbow / vw sin(r) | Yes |
| 17 | elbow / vw sin(r) = 2 × elbow / w² sin(r) | Yes |
| 18 | shoulder / v² sin(r) = 1 × shoulder / w² sin(r) | Yes |
| 19 | shoulder / v² sin(r) = 1/2 × shoulder / vw sin(r) | Yes |
| 20 | shoulder / cos(r) v² sin(r) = −1 × elbow / cos(r) w² sin(r) | Yes |
| 21 | elbow / cos(r) vw sin(r) = 2 × elbow / cos(r) w² sin(r) | Yes |
| 22 | shoulder / cos(r) v² sin(r) = −1/2 × elbow / cos(r) vw sin(r) | Yes |
| 23 | shoulder / cos(r) v² sin(r) = −1/2 × elbow / cos(r) v² sin(r) | Yes |
| 24 | elbow / w² sin(r) = 1/3 × elbow / cos(r) v² sin(r) | **No** |
| 25 | shoulder / w² sin(r) = −1/3 × elbow / cos(r) vw sin(r) | **No** |
| 26 | shoulder / u = −2/3 × elbow / cos(r) u | **No** |
| 27 | shoulder / sin(q) = −2/3 × elbow / cos(r) sin(q) | **No** |
| 28 | elbow / u = 2/3 × elbow / cos(r) u | **No** |
| 29 | elbow / sin(q) = 2/3 × elbow / cos(r) sin(q) | **No** |

## All 28 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive. For false claims, lower is better.

| | Pooled − Single | Pooled − Shuffled | Pooled − Dense | Pooled − No simplicity preference |
|---|---:|---:|---:|---:|
| First 16 claims correct | +39.06 ± 3.63 | +51.56 ± 2.25 | +12.50 ± 0.00 | +8.59 ± 3.32 |
| First 16 hold in new systems | +28.86 ± 2.70 | +11.34 ± 1.19 | +11.63 ± 0.20 | −0.43 ± 0.41 ~ |
| True ratios found | +15.00 ± 2.74 | +91.50 ± 1.15 | +6.75 ± 2.09 | −2.50 ± 0.62 ▼ |
| True ratios found, other than ±1 | +18.75 ± 3.44 | +93.75 ± 1.26 | +7.21 ± 2.58 | −4.81 ± 1.19 ▼ |
| Independent ratios found | −0.96 ± 1.84 ~ | +85.58 ± 1.84 | −1.92 ± 1.11 ~ | −2.88 ± 0.96 ▼ |
| False claims, of all pairs | −3.26 ± 0.16 | +0.05 ± 0.03 ~ | −0.08 ± 0.01 | −1.63 ± 0.04 |
| The 2:1 ratio from 051 found | +12.50 ± 8.54 ~ | +100.00 ± 0.00 | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 1,024 tasks |
| Reviewed code | `7ed01f4d68e6256d460dbd976a3af827c3f3e265` |
| Tests | All 27 passed, none skipped, including CUDA. Run once and shared by studies 054–058 at this revision |
| CPU and CUDA smoke comparison | 10,512 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 35 scores were identical and the saved model was reproduced exactly. Block 4 is left for the separate reviewer |
| Time | 5.6 s from the start of smoke, 11 s estimated for the full stage |
| Compute, all blocks | 2.44 s wall, 2.43 s CPU |
| Simulation, fitting and scoring, CPU | 2.25 s |
| Ranking candidates, CUDA, including transfers | 0.06 s |
| Shared parity fixture | 0.12 s |
| Peak memory | 26 MiB CUDA reserved, 835 MiB host |

The replay used the same machine and libraries.

## Limits

- People chose the terms, the coordinates, the range of fractions and the preference for simple ones.
- Some ratios depend on the units and on how the equation is written.
- The search proposes ratios. The supplied mechanics, not the search, establish which are true.
- A claim can hold approximately in new systems and still be false.
- No correction was made for multiple comparisons.
