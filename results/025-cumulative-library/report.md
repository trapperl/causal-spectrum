# 025 · Can a growing mathematical library accelerate learning?

**The library made learning faster, and it also forgot.** Over the first 128 worlds, accuracy on a fixed exam rose from 42.84% to 76.26%, and the evidence needed fell from 3.10 to 1.42 probes. Later phases then pushed out older formulas, and most of that gain was lost.

**The acceleration check passed, but it came from mixtures.** With more formulas the library can form more pairs, and the exam includes every pair. On single shapes alone there was no sign of acceleration.

| Claim | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Cumulative transfer | Exam accuracy, 128 worlds over none | +33.43 ± 0.85 | Supported |
| | At 128, live over cold | +33.43 ± 0.85 | Supported |
| | At 128, live over recent | +27.94 ± 0.87 | Supported |
| Needs less evidence | Probes saved, 128 worlds over none | +1.68 ± 0.07 | Supported |
| Accelerating improvement | Second 64-world gain minus the first | +6.55 ± 1.59 | Supported, see below |
| Composition | Mixtures at 128, live over cold | +28.08 ± 1.45 | Supported |
| | Mixtures at 128, live over recent | +28.08 ± 1.45 | Supported |
| | Mixtures at 128, live over the same library without pairs | +28.08 ± 1.45 | Supported |
| | Pairs chosen on mixtures at 128, at least 75% | 192 of 192 | Met |
| Adaptation | Altered family, live over frozen | +28.78 ± 4.62 | Supported |
| | Whole second half, live over frozen | +16.95 ± 1.55 | Supported |
| Forgetting | First family, 128 to 224 worlds | −39.84 ± 1.98 | **Forgetting confirmed** |
| Relearning | First family, 224 to 256 worlds | +38.09 ± 2.16 | Supported |
| Retained transfer | Exam at 256, live over cold | +9.65 ± 0.73 | Supported |
| | Reported separately, exam at 256, live over frozen | −23.77 ± 1.10 | **Adverse** |
| Compression | Exam at 128, live minus raw | −0.88 ± 0.27 | Small real loss |
| | The same minus two standard errors, above −3 | −1.43 | Met |

Gains are percentage points, or probes where stated, ± one paired block standard error over 16 blocks. Supported means above two standard errors, adverse means below minus two.

[Summary](summary.json) · [Smoke](smoke.json) · [Saved library](model.json) · [Request](../../requests/025-cumulative-library.md) · [Design](../../binary/CUMULATIVE.md)

## What acceleration means here

Exam accuracy rose 13.44 points over the first 64 worlds and 19.99 over the next 64. This split uses the published scores and was **not** a planned test:

| Part of the exam | Second gain minus the first |
|---|---:|
| Whole exam | +6.55 ± 1.59 |
| Mixtures only | +18.12 ± 1.50 |
| Single shapes only | −2.12 ± 2.07 |

Two formulas make one pair, three make three and four make six. The exam tests all six pairs, so faster gains on mixtures follow from that count as the library fills. The learning method itself never changed.

## What to notice

- **Four slots were not enough for what came later.** Each new family replaced an old formula. By 224 worlds the first family scored 43.75%, about the same as cold at 42.50%.
- **On the exam, stopping at 128 worlds was much better.** The frozen library stayed at 76.26% while live fell to 52.49%. The exam covers the first four families and frozen holds all four, so this measures forgetting and not general ability.
- **On incoming worlds, keeping only the latest formula was slightly better than the full library,** −0.80 ± 0.25 for live over the second half. Phases last 32 worlds, so the latest formula is usually the right one. The full library pays off on mixtures and on families seen earlier.
- **It gave no help with unfamiliar shapes.** Every version scored 30.11% at every checkpoint.

## How it works

Each block is one sequence of 256 worlds in eight phases of 32. The learner is not told when phases change. From each world it gets four probes it chooses itself and one independent check, and may then add, revise or replace a formula. It holds at most four. A separate exam of 32 worlds is scored at the start and every 32 worlds, and never affects learning.

- **Live:** the current library. **Cold:** no library. **Frozen:** the library as it was at 128 worlds.
- **Recent:** only the most recently matched formula. **Raw:** the same slots as uncompressed curves.

## Exam accuracy

Share of forecasts within 0.025 pixel after one and two probes, on the 28 worlds with familiar shapes and mixtures.

| Worlds seen | **Live** | Cold | Frozen | Recent | Raw |
|---:|---:|---:|---:|---:|---:|
| 0 | 42.84% | 42.84% | 42.84% | 42.84% | 42.84% |
| 32 | 48.76% | 42.84% | 48.76% | 48.76% | 48.86% |
| 64 | 56.27% | 42.84% | 56.27% | 48.27% | 56.76% |
| 96 | 66.12% | 42.84% | 66.12% | 47.92% | 66.64% |
| 128 | 76.26% | 42.84% | 76.26% | 48.32% | 77.14% |
| 160 | 67.27% | 42.84% | 76.26% | 42.77% | 67.97% |
| 192 | 60.66% | 42.84% | 76.26% | 42.84% | 61.10% |
| 224 | 50.70% | 42.84% | 76.26% | 42.84% | 51.45% |
| 256 | 52.49% | 42.84% | 76.26% | 48.65% | 52.75% |

### Probes needed

Average number of probes before 58 of 64 forecasts are within 0.05 pixel. A world that never qualifies counts as five.

| Worlds seen | **Live** | Cold | Frozen | Recent | Raw |
|---:|---:|---:|---:|---:|---:|
| 0 | 3.10 | 3.10 | 3.10 | 3.10 | 3.10 |
| 32 | 2.83 | 3.10 | 2.83 | 2.83 | 2.83 |
| 64 | 2.50 | 3.10 | 2.50 | 2.87 | 2.49 |
| 96 | 1.97 | 3.10 | 1.97 | 2.84 | 1.98 |
| 128 | 1.42 | 3.10 | 1.42 | 2.85 | 1.41 |
| 160 | 1.96 | 3.10 | 1.42 | 3.10 | 1.97 |
| 192 | 2.29 | 3.10 | 1.42 | 3.10 | 2.26 |
| 224 | 2.75 | 3.10 | 1.42 | 3.10 | 2.74 |
| 256 | 2.61 | 3.10 | 1.42 | 2.83 | 2.64 |

### Mixtures only

| Worlds seen | **Live** | Cold | Frozen | Recent | Raw |
|---:|---:|---:|---:|---:|---:|
| 0 | 39.23% | 39.23% | 39.23% | 39.23% | 39.23% |
| 32 | 39.23% | 39.23% | 39.23% | 39.23% | 39.23% |
| 64 | 44.22% | 39.23% | 44.22% | 39.23% | 44.56% |
| 96 | 55.63% | 39.23% | 55.63% | 39.23% | 55.71% |
| 128 | 67.32% | 39.23% | 67.32% | 39.23% | 67.86% |
| 160 | 56.68% | 39.23% | 67.32% | 39.23% | 57.14% |
| 192 | 50.08% | 39.23% | 67.32% | 39.23% | 50.43% |
| 224 | 43.47% | 39.23% | 67.32% | 39.23% | 43.59% |
| 256 | 42.24% | 39.23% | 67.32% | 39.23% | 42.26% |

Share of mixtures where live chose a pair, by checkpoint: 0%, 0%, 19.79%, 63.54%, 100%, 86.46%, 67.19%, 44.79%, 28.65%. Without pairs, the same library stayed at 39.23% throughout.

### First family only

| Worlds seen | **Live** | Cold | Frozen | Recent | Raw |
|---:|---:|---:|---:|---:|---:|
| 0 | 42.50% | 42.50% | 42.50% | 42.50% | 42.50% |
| 32 | 84.00% | 42.50% | 84.00% | 84.00% | 84.66% |
| 64 | 83.59% | 42.50% | 83.59% | 42.50% | 84.25% |
| 96 | 83.59% | 42.50% | 83.59% | 42.50% | 84.25% |
| 128 | 83.59% | 42.50% | 83.59% | 42.50% | 84.25% |
| 160 | 83.03% | 42.50% | 83.59% | 42.50% | 83.89% |
| 192 | 48.61% | 42.50% | 83.59% | 42.50% | 48.74% |
| 224 | 43.75% | 42.50% | 83.59% | 42.50% | 43.59% |
| 256 | 81.84% | 42.50% | 83.59% | 83.19% | 82.39% |

## Accuracy on incoming worlds

Each world is scored before the library learns from it.

| Phase | **Live** | Cold | Frozen | Recent | Raw |
|---|---:|---:|---:|---:|---:|
| 1. First family | 83.55% | 49.06% | 83.55% | 83.55% | 83.79% |
| 2. Second | 82.22% | 47.47% | 82.22% | 82.98% | 84.03% |
| 3. Third | 80.82% | 48.28% | 80.82% | 81.93% | 81.81% |
| 4. Fourth | 81.45% | 48.43% | 81.45% | 83.14% | 82.26% |
| 5. Fourth, altered | 78.88% | 48.72% | 50.09% | 79.90% | 78.90% |
| 6. Fifth | 71.87% | 44.45% | 50.32% | 72.35% | 73.56% |
| 7. Sixth | 88.22% | 46.05% | 66.18% | 88.45% | 90.19% |
| 8. First returns | 80.39% | 48.23% | 84.96% | 81.87% | 80.81% |
| Second half, 5 to 8 | 79.84% | 46.86% | 62.89% | 80.64% | 80.87% |
| First two worlds of the return | 46.78% | 45.09% | 87.23% | 45.09% | 45.56% |
| Last 16 worlds of the return | 83.44% | 48.37% | 84.98% | 84.92% | 84.38% |

On the return of the first family, live started at 46.78% and reached 83.44% over the last 16 worlds. Frozen had kept that formula and began at 87.23%.

## How the library changed

| Event | Count of 4,096 worlds |
|---|---:|
| Formula added to a free slot | 64 |
| Formula added by replacing another | 48 |
| Formula revised | 3,731 |
| Revision rejected, old formula kept | 75 |
| No change | 178 |

All 16 blocks filled four slots by 128 worlds, revised a formula in the altered phase, replaced one in the next two phases and replaced one when the first family returned. These counts do not show that each update found the right shape.

## Learned equations, block zero

The library after 256 worlds. Here z is the filtered push, from −1 to 1, and the response is z plus a weighted sum of these.

| Formula number | Equation | Worlds used | Last matched |
|---:|---|---:|---:|
| 4 | (7.387 − 92.118z² + 255.705z⁴ − 196.821z⁶ + 36.982z⁸)z(1 − z²) / (1 + 2z²) | 64 | 160 |
| 5 | (−0.563 + 58.351z² − 173.527z⁴ + 104.156z⁶)z(1 − z²) / (1 + 4z²) | 31 | 192 |
| 6 | (2.447 − 31.943z² + 107.763z⁴ − 69.153z⁶)z(1 − z²) / (1 + 2z²) | 30 | 224 |
| 7 | (2.812 − 0.371z² − 0.977z⁴)z(1 − z²) | 32 | 256 |

Seven formulas were created in this block and numbers 1 to 3 were replaced. The last one was learned after the first family returned.

## All 239 paired comparisons

▼ marks adverse (33), ~ marks inconclusive (124), and the rest are supported gains.

**Exam accuracy**

| Worlds seen | Live − cold | Live − frozen | Live − recent | Live − raw |
|---:|---:|---:|---:|---:|
| 0 | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| 32 | +5.93 ± 0.28 | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | −0.09 ± 0.06 ~ |
| 64 | +13.44 ± 0.63 | +0.00 ± 0.00 ~ | +8.01 ± 0.48 | −0.48 ± 0.24 ▼ |
| 96 | +23.28 ± 0.88 | +0.00 ± 0.00 ~ | +18.20 ± 0.78 | −0.52 ± 0.30 ~ |
| 128 | +33.43 ± 0.85 | +0.00 ± 0.00 ~ | +27.94 ± 0.87 | −0.88 ± 0.27 ▼ |
| 160 | +24.44 ± 1.22 | −8.99 ± 1.27 ▼ | +24.51 ± 1.22 | −0.69 ± 0.31 ▼ |
| 192 | +17.83 ± 1.14 | −15.60 ± 1.34 ▼ | +17.83 ± 1.14 | −0.44 ± 0.43 ~ |
| 224 | +7.86 ± 1.24 | −25.56 ± 1.49 ▼ | +7.86 ± 1.24 | −0.75 ± 0.35 ▼ |
| 256 | +9.65 ± 0.73 | −23.77 ± 1.10 ▼ | +3.84 ± 0.56 | −0.27 ± 0.35 ~ |

**Probes saved**

| Worlds seen | Live − cold | Live − frozen | Live − recent | Live − raw |
|---:|---:|---:|---:|---:|
| 0 | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| 32 | +0.26 ± 0.03 | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | −0.00 ± 0.00 ~ |
| 64 | +0.60 ± 0.04 | +0.00 ± 0.00 ~ | +0.38 ± 0.04 | −0.01 ± 0.01 ~ |
| 96 | +1.12 ± 0.06 | +0.00 ± 0.00 ~ | +0.86 ± 0.06 | +0.00 ± 0.02 ~ |
| 128 | +1.68 ± 0.07 | +0.00 ± 0.00 ~ | +1.44 ± 0.06 | −0.01 ± 0.02 ~ |
| 160 | +1.14 ± 0.11 | −0.54 ± 0.09 ▼ | +1.14 ± 0.11 | +0.01 ± 0.02 ~ |
| 192 | +0.81 ± 0.09 | −0.87 ± 0.10 ▼ | +0.81 ± 0.09 | −0.02 ± 0.04 ~ |
| 224 | +0.35 ± 0.09 | −1.33 ± 0.09 ▼ | +0.35 ± 0.09 | −0.01 ± 0.03 ~ |
| 256 | +0.49 ± 0.08 | −1.19 ± 0.06 ▼ | +0.23 ± 0.06 | +0.03 ± 0.03 ~ |

**Mixtures**

| Worlds seen | Live − cold | Live − frozen | Live − recent | Live − raw | Live − no pairs |
|---:|---:|---:|---:|---:|---:|
| 0 | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| 32 | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| 64 | +4.98 ± 0.67 | +0.00 ± 0.00 ~ | +4.98 ± 0.67 | −0.34 ± 0.34 ~ | +4.98 ± 0.67 |
| 96 | +16.40 ± 1.07 | +0.00 ± 0.00 ~ | +16.40 ± 1.07 | −0.08 ± 0.36 ~ | +16.40 ± 1.07 |
| 128 | +28.08 ± 1.45 | +0.00 ± 0.00 ~ | +28.08 ± 1.45 | −0.54 ± 0.33 ~ | +28.08 ± 1.45 |
| 160 | +17.45 ± 1.47 | −10.64 ± 1.46 ▼ | +17.45 ± 1.47 | −0.46 ± 0.45 ~ | +17.45 ± 1.47 |
| 192 | +10.84 ± 1.39 | −17.24 ± 1.56 ▼ | +10.84 ± 1.39 | −0.35 ± 0.56 ~ | +10.84 ± 1.39 |
| 224 | +4.24 ± 1.12 | −23.84 ± 1.84 ▼ | +4.24 ± 1.12 | −0.12 ± 0.46 ~ | +4.24 ± 1.12 |
| 256 | +3.01 ± 1.11 | −25.08 ± 1.73 ▼ | +3.01 ± 1.11 | −0.02 ± 0.50 ~ | +3.01 ± 1.11 |

**First family**

| Worlds seen | Live − cold | Live − frozen | Live − recent | Live − raw |
|---:|---:|---:|---:|---:|
| 0 | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| 32 | +41.49 ± 1.93 | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | −0.66 ± 0.45 ~ |
| 64 | +41.09 ± 1.93 | +0.00 ± 0.00 ~ | +41.09 ± 1.93 | −0.66 ± 0.45 ~ |
| 96 | +41.09 ± 1.93 | +0.00 ± 0.00 ~ | +41.09 ± 1.93 | −0.66 ± 0.45 ~ |
| 128 | +41.09 ± 1.93 | +0.00 ± 0.00 ~ | +41.09 ± 1.93 | −0.66 ± 0.45 ~ |
| 160 | +40.53 ± 1.86 | −0.56 ± 0.56 ~ | +40.53 ± 1.86 | −0.85 ± 0.64 ~ |
| 192 | +6.10 ± 2.31 | −34.99 ± 1.81 ▼ | +6.10 ± 2.31 | −0.13 ± 1.08 ~ |
| 224 | +1.25 ± 1.97 ~ | −39.84 ± 1.98 ▼ | +1.25 ± 1.97 ~ | +0.16 ± 0.44 ~ |
| 256 | +39.33 ± 2.15 | −1.76 ± 0.98 ~ | −1.35 ± 0.69 ~ | −0.55 ± 0.46 ~ |

**Unfamiliar shapes:** all 36 comparisons are exactly zero.

**Incoming worlds**

| Phase | Live − cold | Live − frozen | Live − recent | Live − raw |
|---|---:|---:|---:|---:|
| 1. First family | +34.49 ± 2.23 | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | −0.25 ± 0.33 ~ |
| 2. Second | +34.75 ± 2.69 | +0.00 ± 0.00 ~ | −0.76 ± 0.25 ▼ | −1.80 ± 0.76 ▼ |
| 3. Third | +32.53 ± 2.45 | +0.00 ± 0.00 ~ | −1.11 ± 0.26 ▼ | −0.99 ± 0.75 ~ |
| 4. Fourth | +33.02 ± 2.42 | +0.00 ± 0.00 ~ | −1.69 ± 0.34 ▼ | −0.81 ± 0.49 ~ |
| 5. Fourth, altered | +30.16 ± 2.00 | +28.78 ± 4.62 | −1.02 ± 0.60 ~ | −0.02 ± 0.48 ~ |
| 6. Fifth | +27.42 ± 1.01 | +21.55 ± 2.31 | −0.48 ± 0.19 ▼ | −1.69 ± 0.40 ▼ |
| 7. Sixth | +42.17 ± 1.27 | +22.04 ± 4.35 | −0.23 ± 0.50 ~ | −1.97 ± 0.60 ▼ |
| 8. First returns | +32.16 ± 2.63 | −4.57 ± 0.84 ▼ | −1.48 ± 0.34 ▼ | −0.42 ± 0.39 ~ |
| Second half, 5 to 8 | +32.98 ± 0.75 | +16.95 ± 1.55 | −0.80 ± 0.25 ▼ | −1.03 ± 0.18 ▼ |
| First two worlds of the return | +1.68 ± 2.04 ~ | −40.45 ± 4.92 ▼ | +1.68 ± 2.04 ~ | +1.22 ± 0.85 ~ |
| Last 16 worlds of the return | +35.07 ± 2.98 | −1.54 ± 0.84 ~ | −1.48 ± 0.50 ▼ | −0.94 ± 0.45 ▼ |

**Live against its own earlier checkpoints**

| Comparison | Difference |
|---|---:|
| Exam, 128 over 0 | +33.43 ± 0.85 |
| Probes saved, 128 over 0 | +1.68 ± 0.07 |
| Second gain minus first | +6.55 ± 1.59 |
| Exam, 256 over 0 | +9.65 ± 0.73 |
| First family, 224 over 128 | −39.84 ± 1.98 ▼ |
| First family, 256 over 224 | +38.09 ± 2.16 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 4,096 training worlds and 512 exam worlds |
| Reviewed code | `911e2e73da1d9ef6f8b975d04279b0af708102fc` |
| Tests | All 32 passed, none skipped, including CUDA |
| CPU and CUDA smoke comparison | 50,000 integer costs identical, reference digest matched |
| CPU replay after the run | **All 16 blocks matched.** Every score was identical and the saved library was reproduced exactly, with no use of the allowed tolerances |
| Timing block | 0.81 s, 317 training worlds per second |
| Time | 17.3 s from the start of smoke, 24 s estimated for the full stage |
| Fitting, library updates and scoring, CPU | 11.07 s |
| Planning, CUDA, including transfers | 0.60 s, 5% of the time |
| Simulation and rendering, CPU | 1.57 s |
| All blocks | 13.23 s wall, 13.23 s CPU, 310 training worlds per second |
| Peak memory | 176 MiB CUDA reserved, 847 MiB host |

The replay ran on the same machine and libraries, so a replay elsewhere is still worthwhile.

## Limits

- **People chose the form of the formulas,** the four-slot limit and the rules for adding, revising and replacing them.
- All the shapes are built from a few related waves, so different formulas can give similar curves. Good forecasts do not prove the true shape was found.
- The learner was told the push filter, that the response is symmetric, and its value at full push.
- Everything is one-dimensional motion in simple simulated images. No correction was made for multiple comparisons.
