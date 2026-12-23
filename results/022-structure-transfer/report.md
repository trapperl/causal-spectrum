# 022 · How much does a discovered equation help in a new world?

**Supported, though the forecasts are still poor.** Knowing which terms matter from a related world clearly beat all four alternatives when only 28 commands were available. Even so, only 36.08% of its 8-step forecasts in representable worlds were within a pixel.

| Evidence fixed before the run | Result | Outcome |
|---|---:|---|
| Representable worlds, 8-step forecasts, transfer over cold | +10.53 ± 1.05 | Supported |
| Representable worlds, 8-step forecasts, transfer over wrong | +28.84 ± 1.51 | Supported |
| Representable worlds, 8-step forecasts, transfer over copy | +34.93 ± 1.94 | Supported |
| Representable worlds, 8-step forecasts, transfer over old | +28.91 ± 1.51 | Supported |

Gains are percentage points, ± one paired block standard error over 16 blocks. Supported means above two standard errors, adverse means below minus two.

A model is learned from 256 commands in one world. A second world has the same added terms, but a new camera view, new basic physics and new strengths. Every learner there gets the same 29 frames and 28 commands.

[Summary](summary.json) · [Smoke](smoke.json) · [Saved model](model.json) · [Request](../../requests/022-structure-transfer.md) · [Design](../../binary/INQUIRY.md)

## Forecasts

| | 1 step, within 0.1 | 4 steps, within 1 | 8 steps, within 1 | 8 steps, within 0.25 |
|---|---:|---:|---:|---:|
| Transfer: borrowed terms, new numbers | 44.75% | 62.04% | 34.11% | 6.47% |
| Cold: discovers from scratch | 33.47% | 46.94% | 25.00% | 4.60% |
| Wrong: another world's terms | 15.43% | 23.95% | 10.68% | 1.64% |
| Copy: source numbers unchanged | 3.05% | 4.13% | 1.18% | 0.07% |
| Old: original nine terms | 16.67% | 25.61% | 11.16% | 1.92% |

| | Representable worlds, 8 steps | Saturated worlds, 8 steps | No added force, 8 steps |
|---|---:|---:|---:|
| Transfer: borrowed terms, new numbers | 36.08% | 15.92% | 40.43% |
| Cold: discovers from scratch | 25.55% | 8.69% | 37.99% |
| Wrong: another world's terms | 7.24% | 5.96% | 36.04% |
| Copy: source numbers unchanged | 1.16% | 1.27% | 1.27% |
| Old: original nine terms | 7.18% | 5.76% | 40.43% |

- **With no added force, transfer and the old model are the same,** as there is nothing to borrow. Cold did slightly worse there, +2.44 ± 1.06 for transfer.
- Copying the numbers fails almost completely. That is expected, since the second world's physics were drawn afresh.
- The wrong terms did about as badly as using none in representable worlds.

## Flying to a goal

| | Goal flight, within 1 | Goal flight, within 0.5 |
|---|---:|---:|
| Transfer: borrowed terms, new numbers | 86.77% | 45.90% |
| Cold: discovers from scratch | 73.68% | 37.33% |

Scores are the last 8 of 32 commands. Camera feedback at every step makes this much more forgiving than an 8-step forecast.

## All 30 paired comparisons

▼ marks a result significantly worse for the first-named method, ~ marks inconclusive, and the rest are supported gains.

| | transfer − cold | transfer − wrong | transfer − copy | transfer − old |
|---|---:|---:|---:|---:|
| 1 step, within 0.1 | +11.28 ± 0.98 | +29.32 ± 1.35 | +41.70 ± 1.64 | +28.08 ± 1.14 |
| 4 steps, within 1 | +15.10 ± 1.35 | +38.09 ± 1.28 | +57.91 ± 1.76 | +36.43 ± 1.08 |
| 8 steps, within 1 | +9.11 ± 0.90 | +23.43 ± 1.19 | +32.92 ± 1.62 | +22.95 ± 1.07 |
| 8 steps, within 0.25 | +1.87 ± 0.28 | +4.83 ± 0.53 | +6.40 ± 0.54 | +4.55 ± 0.39 |
| Representable worlds, 8 steps | +10.53 ± 1.05 | +28.84 ± 1.51 | +34.93 ± 1.94 | +28.91 ± 1.51 |
| Saturated worlds, 8 steps | +7.23 ± 1.86 | +9.96 ± 1.49 | +14.65 ± 1.62 | +10.16 ± 1.72 |
| No added force, 8 steps | +2.44 ± 1.06 | +4.39 ± 1.99 | +39.16 ± 3.30 | +0.00 ± 0.00 ~ |
| Goal flight, within 1 | +13.09 ± 1.41 | – | – | – |
| Goal flight, within 0.5 | +8.57 ± 0.99 | – | – | – |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 512 worlds |
| Reviewed code | `cfdc1c9900b079d2ef85d2c49812e56d1571fc74` |
| Tests | All 41 passed, none skipped, including CUDA. One test run was shared by 019–023, as requested |
| CPU and CUDA smoke comparison | 325,000 planning costs identical, reference digest matched |
| CPU replay after the run | **All 16 blocks matched.** Every score was identical and the saved model was reproduced exactly, with no use of the allowed tolerances |
| Timing block | 0.66 s, 48.7 worlds per second |
| Time | 15.1 s from the start of smoke, 21 s estimated for the full stage |
| Fitting in both worlds, CPU | 6.33 s |
| Planning, CUDA, including transfers | 2.04 s, 19% of the time |
| Simulation, vision and scoring, CPU | 2.49 s |
| All blocks | 10.99 s wall, 10.98 s CPU, 46.6 worlds per second |
| Peak memory | 6 MiB CUDA reserved, 845 MiB host |

The replay ran on the same machine and libraries, so a replay elsewhere is still worthwhile.

## Limits

- The second world was guaranteed to share the same terms. The learner did not have to judge whether borrowing was sensible.
- Everything is simulated, with simple images.
- No correction was made for multiple comparisons.
