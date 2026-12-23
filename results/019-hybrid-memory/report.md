# 019 · Can a pilot recall old physics without stopping to test?

**Split, so the full claim fails.** Adding recall to learning while flying helped a little. But the pilot that stopped to probe and also used recall did better still, even after paying for its probes.

| Evidence fixed before the run | Result | Outcome |
|---|---:|---|
| On target after the last three changes, hybrid over passive | +0.95 ± 0.41 | Supported |
| Changing worlds on target, hybrid over memory | −3.20 ± 0.45 | **Adverse** |

Gains are percentage points, ± one paired block standard error over 16 blocks. Supported means above two standard errors, adverse means below minus two.

Changing worlds follow A B C B A B, so the last three changes all return to earlier physics. Each world is one 128-command flight with four goals, and a quarter of the worlds never change. Probes use up commands. On target means within one pixel.

[Summary](summary.json) · [Smoke](smoke.json) · [Saved model](model.json) · [Request](../../requests/019-hybrid-memory.md) · [Design](../../binary/INQUIRY.md)

## Results

| | On target, changing worlds | On target, stable worlds | On target after last three changes | Targets reached |
|---|---:|---:|---:|---:|
| Hybrid: recall while flying, never probes | 35.71% | 75.16% | 21.55% | 91.15% |
| Passive: learns while flying, no recall | 34.86% | 75.16% | 20.59% | 90.69% |
| Memory: probes plus recall | 38.91% | 75.16% | 28.22% | 90.23% |
| Adaptive: probes, no recall | 22.87% | 75.16% | 7.73% | 75.91% |

| | Free time | Next-step forecasts within 0.25 | Ever recalled correctly | Ever recalled wrongly |
|---|---:|---:|---:|---:|
| Hybrid: recall while flying, never probes | 100% | 70.96% | 97.92% | 2.60% |
| Passive: learns while flying, no recall | 100% | 66.89% | 0% | 0% |
| Memory: probes plus recall | 76.34% | 81.41% | 100% | 0.26% |
| Adaptive: probes, no recall | 56.61% | 76.03% | 0% | 0% |

Forecasts and free time cover changing worlds only. Recall is counted once per changing world, and a world can have both a correct and a wrong one.

- **The hybrid recalled about as often as memory, but with more mistakes:** 10 of 384 changing worlds against 1 of 384.
- Its forecasts were also 10.45 ± 0.27 points worse than memory's. One possible reason is that probes give cleaner fits to store and recall. This study does not isolate that.
- Stable worlds were identical for all four.

## All 24 paired comparisons

▼ marks a result significantly worse for the first-named method, ~ marks inconclusive, and the rest are supported gains. For wrong recalls more is worse, so a positive difference is marked ▼.

| | hybrid − passive | hybrid − memory | hybrid − adaptive |
|---|---:|---:|---:|
| On target, changing worlds | +0.85 ± 0.15 | −3.20 ± 0.45 ▼ | +12.84 ± 0.54 |
| On target, stable worlds | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| Free time | +0.00 ± 0.00 ~ | +23.66 ± 0.13 | +43.39 ± 0.50 |
| Next-step forecasts within 0.25 | +4.07 ± 0.20 | −10.45 ± 0.27 ▼ | −5.07 ± 0.44 ▼ |
| On target after last three changes | +0.95 ± 0.41 | −6.68 ± 0.64 ▼ | +13.82 ± 0.76 |
| Ever recalled correctly | +97.92 ± 0.76 | −2.08 ± 0.76 ▼ | +97.92 ± 0.76 |
| Ever recalled wrongly | +2.60 ± 0.64 ▼ | +2.34 ± 0.66 ▼ | +2.60 ± 0.64 ▼ |
| Targets reached | +0.46 ± 0.13 | +0.91 ± 0.53 ~ | +15.23 ± 1.16 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 512 worlds |
| Reviewed code | `cfdc1c9900b079d2ef85d2c49812e56d1571fc74` |
| Tests | All 41 passed, none skipped, including CUDA. One test run was shared by 019–023, as requested |
| CPU and CUDA smoke comparison | 2,565,000 planning costs identical, reference digest matched |
| CPU replay after the run | **All 16 blocks matched.** Every score was identical and the saved model was reproduced exactly, with no use of the allowed tolerances |
| Timing block | 0.93 s, 34.4 worlds per second |
| Time | 20.8 s from the start of smoke, 26 s estimated for the full stage |
| Initial discovery, CPU | 3.68 s |
| Planning, CUDA, including transfers | 5.54 s, 34% of the time |
| Simulation, vision, online learning and scoring, CPU | 6.83 s |
| All blocks | 16.17 s wall, 16.16 s CPU, 31.7 worlds per second |
| Peak memory | 24 MiB CUDA reserved, 814 MiB host |

The replay ran on the same machine and libraries, so a replay elsewhere is still worthwhile.

## Limits

- The physics and their return pattern were built for this test, and the rules for probing and recall were set by hand.
- Everything is simulated, with simple images.
- No correction was made for multiple comparisons.
