# 024 · Can a glider design experiments and reuse the mathematics it discovers?

**Five of the six decisions passed. The compression check missed its limit.** The learner turned video into short formulas, reused them to learn new worlds faster, and combined two of them in mixtures it had never seen. Replacing the raw curves with formulas may have cost more accuracy than the design allowed.

| Decision | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| 1. Did it learn reusable operators? | Both source shapes covered, at least 12 of 16 blocks | 16 of 16 | Met |
| | Early forecasts within 0.025, active over cold | +27.61 ± 1.64 | Supported |
| | The same, on identical data, over a refit with no library | +29.37 ± 1.64 | Supported |
| 2. Does experimental design help? | Early forecasts within 0.025, active over random | +10.51 ± 1.38 | Supported |
| | Active over spread | +4.40 ± 1.47 | Supported |
| | Separately, active over the fixed schedule | +3.00 ± 0.86 | Supported |
| 3. Can it combine separate responses? | Mixtures within 0.025, active over cold | +26.87 ± 2.47 | Supported |
| | Two operators chosen on mixtures, at least 75% | 127 of 128 (99.22%) | Met |
| 4. Does it reject the wrong knowledge? | Library declined on unfamiliar responses, at least 90% | 64 of 64 | Met |
| | Linear chosen on linear worlds, at least 95% | 63 of 64 (98.44%) | Met |
| 5. What does compression cost? | Early forecasts within 0.025, active minus raw | −1.31 ± 1.08 | |
| | The same minus two standard errors, above −3 | −3.47 | **Not met** |
| 6. Does knowledge improve control? | Goals reached, active over cold | +1.49 ± 0.30 | Supported |
| | Goals reached, active over random | +4.93 ± 0.62 | Supported |
| | Reported separately, active over the fixed schedule | −0.10 ± 0.15 | Inconclusive |

Gains are percentage points, ± one paired block standard error over 16 blocks. Supported means above two standard errors, adverse means below minus two.

[Summary](summary.json) · [Smoke](smoke.json) · [Saved model](model.json) · [Request](../../requests/024-autonomous-scientist.md) · [Design](../../binary/SCIENTIST.md)

## What to notice

- **Compression is unresolved, not shown to be harmful.** Formulas scored 1.31 points below raw curves, which is itself inconclusive. The uncertainty is too wide to rule out a loss of more than three points.
- **A planned schedule was nearly as good.** Active beat it after the first probe and at the strict 0.025-pixel limit. Within 0.10 pixel from the second probe on, and on goals, the two could not be told apart.
- **One of the 101 comparisons was adverse.** On mixtures within 0.025 pixel, the spread probes beat active, −6.01 ± 2.45 for active. Spread was worse on early forecasts overall and on unfamiliar responses.
- **The advantage is speed.** By four probes every arm except random was above 99.8% within 0.10 pixel, with or without a library. Building the library also took seven probes in each of 32 source worlds, which these scores do not charge for.

## The task

A bright object is pushed sideways and moves by an unknown, curved response to the push. In each block, 32 source worlds each contain one of two hidden shapes. The learner runs six probes of its own choosing per world, plus a seventh chosen independently to check any formula it proposes. The formulas are then frozen. The 32 new target worlds are 16 single shapes, 8 mixtures, 4 unfamiliar shapes and 4 plain linear responses.

## Learned equations, block zero

Here z is the filtered push, from −1 to 1. The full response is h(z) = z plus a weighted sum of the operators.

| Operator | Formula | Fitted parameters | Source worlds |
|---|---|---:|---:|
| G1 | (5.477 − 21.816z² + 19.340z⁴ − 5.071z⁶)z(1 − z²) | 4 | 16 |
| G2 | 3.889 z(1 − z²) / (1 + 2z²) | 2 | 16 |

Parameters count the coefficients plus any nonzero denominator. A raw curve stores 33 values. Every block kept exactly two operators. Across all 16 blocks the counts were 2 in 4 operators, 3 in 13 operators, 4 in 14 operators, 5 in 1 operator. The figures beyond block zero come from the CPU replay, whose scores matched exactly.

The saved example is the first target world. After four probes it chose **G1 and G2** together, with 98.2% of the model's evidence.

In the source worlds, 512 of 512 hidden shapes were matched by an accepted operator, and 512 of 512 independent check forecasts were within 0.10 pixel.

## Forecasts

The share of 64 held-out four-press paths per target, within 0.10 pixel.

| | After 1 probe | After 2 | After 3 | After 4 |
|---|---:|---:|---:|---:|
| **Active** | 95.80% | 99.40% | 99.81% | 99.95% |
| Random probes | 84.59% | 94.88% | 97.97% | 98.73% |
| Cold: no library | 93.89% | 97.81% | 99.76% | 99.90% |
| Fixed: planned schedule | 94.25% | 99.54% | 99.71% | 99.91% |
| Raw: uncompressed curves | 96.10% | 99.27% | 99.84% | 99.98% |
| Spread: biggest disagreement | 80.63% | 97.92% | 99.57% | 99.92% |

| | Single, after 2 | Mixture, after 2 | Unfamiliar, after 2 | Linear, after 2 | Mixture, after 4 |
|---|---:|---:|---:|---:|---:|
| **Active** | 99.96% | 99.72% | 95.92% | 100% | 100% |
| Random probes | 98.90% | 96.72% | 70.12% | 99.88% | 99.40% |
| Cold: no library | 98.60% | 97.05% | 93.97% | 100% | 99.93% |
| Fixed: planned schedule | 99.93% | 99.76% | 97.07% | 100% | 99.96% |
| Raw: uncompressed curves | 99.91% | 99.77% | 95.00% | 100% | 99.99% |
| Spread: biggest disagreement | 100% | 99.51% | 84.33% | 100% | 100% |

Early scores combine one and two probes on single shapes and mixtures.

| | Early, within 0.10 | Early, within 0.025 | Mixture, within 0.025 | Curve recovered after 2 | Curve recovered after 4 |
|---|---:|---:|---:|---:|---:|
| **Active** | 99.36% | 81.33% | 77.86% | 99.61% | 100% |
| Random probes | 93.36% | 70.82% | 68.43% | 87.11% | 92.97% |
| Cold: no library | 97.20% | 53.71% | 50.99% | 100% | 100% |
| Fixed: planned schedule | 99.28% | 78.33% | 72.17% | 99.80% | 100% |
| Raw: uncompressed curves | 99.44% | 82.64% | 79.46% | 100% | 100% |
| Spread: biggest disagreement | 91.96% | 76.93% | 83.86% | 95.90% | 100% |

On exactly the same images from active's first two probes, the learner with its library scored 81.33% within 0.025 pixel, against 51.96% without it.

## Choosing explanations and reaching goals

All measured after two probes.

| | One operator used on singles | Two operators used on mixtures | Library declined on unfamiliar | Linear chosen on linear | Linear rejected on nonlinear | Goals reached |
|---|---:|---:|---:|---:|---:|---:|
| **Active** | 97.66% | 99.22% | 100% | 98.44% | 100% | 98.54% |
| Random probes | 94.53% | 96.88% | 98.44% | 98.44% | 100% | 93.60% |
| Cold: no library | 0% | 0% | 100% | 100% | 100% | 97.05% |
| Fixed: planned schedule | 98.83% | 97.66% | 100% | 95.31% | 100% | 98.63% |
| Raw: uncompressed curves | 96.88% | 99.22% | 100% | 98.44% | 100% | 98.56% |
| Spread: biggest disagreement | 97.66% | 98.44% | 100% | 98.44% | 100% | 97.14% |

Cold has no library, so it cannot use one and always declines it. These checks show which explanation was picked, not that it was correct. Declining the library on unfamiliar shapes still left active with 95.92% of forecasts within 0.10 pixel. Goals count as reached within 0.10 pixel, and unreachable goals count as misses.

## All 101 paired comparisons

▼ marks adverse, ~ marks inconclusive, and the rest are supported gains.

| | Active − random | Active − cold | Active − fixed | Active − raw | Active − spread |
|---|---:|---:|---:|---:|---:|
| After 1 probe | +11.21 ± 1.21 | +1.91 ± 0.54 | +1.54 ± 0.28 | −0.31 ± 0.38 ~ | +15.17 ± 1.83 |
| After 2 | +4.52 ± 0.52 | +1.59 ± 0.23 | −0.14 ± 0.08 ~ | +0.13 ± 0.12 ~ | +1.48 ± 0.45 |
| After 3 | +1.84 ± 0.36 | +0.05 ± 0.07 ~ | +0.10 ± 0.06 ~ | −0.04 ± 0.04 ~ | +0.23 ± 0.14 ~ |
| After 4 | +1.22 ± 0.24 | +0.05 ± 0.04 ~ | +0.05 ± 0.04 ~ | −0.02 ± 0.02 ~ | +0.03 ± 0.04 ~ |
| Single, after 2 | +1.06 ± 0.43 | +1.36 ± 0.25 | +0.03 ± 0.06 ~ | +0.04 ± 0.04 ~ | −0.04 ± 0.04 ~ |
| Mixture, after 2 | +3.00 ± 0.81 | +2.67 ± 0.60 | −0.04 ± 0.18 ~ | −0.05 ± 0.16 ~ | +0.21 ± 0.52 ~ |
| Unfamiliar, after 2 | +25.81 ± 2.91 | +1.95 ± 0.92 | −1.15 ± 0.60 ~ | +0.93 ± 0.65 ~ | +11.60 ± 3.01 |
| Linear, after 2 | +0.12 ± 0.12 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| Early, within 0.10 | +6.01 ± 0.75 | +2.16 ± 0.37 | +0.08 ± 0.17 ~ | −0.08 ± 0.07 ~ | +7.41 ± 1.19 |
| Curve recovered after 2 | +12.50 ± 1.03 | −0.39 ± 0.27 ~ | −0.20 ± 0.20 ~ | −0.39 ± 0.27 ~ | +3.71 ± 1.18 |
| Curve recovered after 4 | +7.03 ± 0.83 | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| One operator used on singles | +3.12 ± 1.80 ~ | +97.66 ± 0.78 | −1.17 ± 0.85 ~ | +0.78 ± 0.97 ~ | +0.00 ± 0.99 ~ |
| Two operators used on mixtures | +2.34 ± 2.05 ~ | +99.22 ± 0.78 | +1.56 ± 1.07 ~ | +0.00 ± 1.14 ~ | +0.78 ± 1.79 ~ |
| Library declined on unfamiliar | +1.56 ± 1.56 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| Linear chosen on linear | +0.00 ± 2.28 ~ | −1.56 ± 1.56 ~ | +3.12 ± 2.13 ~ | +0.00 ± 0.00 ~ | +0.00 ± 2.28 ~ |
| Goals reached | +4.93 ± 0.62 | +1.49 ± 0.30 | −0.10 ± 0.15 ~ | −0.02 ± 0.13 ~ | +1.39 ± 0.52 |
| Mixture, after 4 | +0.60 ± 0.22 | +0.07 ± 0.04 ~ | +0.04 ± 0.03 ~ | +0.01 ± 0.01 ~ | +0.00 ± 0.00 ~ |
| Early, within 0.025 | +10.51 ± 1.38 | +27.61 ± 1.64 | +3.00 ± 0.86 | −1.31 ± 1.08 ~ | +4.40 ± 1.47 |
| Mixture, within 0.025 | +9.42 ± 3.11 | +26.87 ± 2.47 | +5.69 ± 2.25 | −1.60 ± 1.83 ~ | −6.01 ± 2.45 ▼ |
| Linear rejected on nonlinear | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |

The 101st is active over the no-library refit on the same data, +29.37 ± 1.64.

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 512 source and 512 target worlds |
| Reviewed code | `93384e2152f9ff9526ccfcb44a90c07ff1a3d728` |
| Tests | All 30 passed, none skipped, including CUDA |
| CPU and CUDA smoke comparison | 355,000 integer costs identical, reference digest matched |
| CPU replay after the run | **All 16 blocks matched.** Every score was identical and the saved model was reproduced exactly, with no use of the allowed tolerances |
| Timing block | 0.14 s, 223.7 source and target pairs per second |
| Time | 5.6 s from the start of smoke, 11 s estimated for the full stage |
| Fitting and image measurement, CPU | 0.98 s |
| Planning, CUDA, including transfers | 0.39 s, 17% of the time |
| Simulation, rendering and scoring, CPU | 0.97 s |
| All blocks | 2.35 s wall, 2.34 s CPU, 218.1 pairs per second |
| Peak memory | 24 MiB CUDA reserved, 822 MiB host |

The replay ran on the same machine and libraries, so a replay elsewhere is still worthwhile.

## Limits

- **People chose the form of the formulas** and the rule for adding them together. The learner chose how many to keep, their coefficients and when to use them.
- The learner was told the push filter, that the response is symmetric, and its value at full push.
- Targets in a block share the source shapes by design, so useful transfer was available. There were only 64 unfamiliar and 64 linear worlds.
- This is one-dimensional motion in simple simulated images, tested only within the range of pushes used.
- No correction was made for multiple comparisons.
