# 023 · Does a discovered world model improve the JEPA?

**The attachment works, but the JEPA adds nothing to it.** Giving the JEPA the discovered model greatly improved its predictions. The discovered model did just as well alone, and slightly better with a simple non-neural readout.

| Evidence fixed before the run | Result | Outcome |
|---|---:|---|
| **Attachment:** within 0.25 pixel, attached over JEPA alone | +59.01 ± 0.36 | Supported |
| **Attachment:** within 0.25 pixel, attached over original-model attachment | +54.64 ± 0.28 | Supported |
| **Attachment:** within 0.25 pixel, attached over another world's model | +59.18 ± 0.33 | Supported |
| **Neural synergy:** attached over the discovered model alone | −0.23 ± 0.15 | Inconclusive |
| attached over the same readout without the JEPA | −0.33 ± 0.04 | **Adverse** |
| Neural synergy needs both gains | Neither | **Claim fails** |

Gains are percentage points, ± one paired block standard error over 16 blocks. Supported means above two standard errors, adverse means below minus two.

One small JEPA is trained per block for 40 steps, with 1,009,088 trainable weights. It is then frozen, and simple readouts are fitted for each world. The task is to predict where the object ends up after one push and three coasts.

[Summary](summary.json) · [Smoke](smoke.json) · [Saved model](model.json) · [Request](../../requests/023-jepa-attachment.md) · [Design](../../binary/INQUIRY.md)

## Predicting endpoints

| | Endpoint within 1 | Endpoint within 0.25 |
|---|---:|---:|
| JEPA alone | 67.12% | 32.57% |
| JEPA plus discovered model | 98.38% | 91.58% |
| JEPA plus original nine-term model | 67.54% | 36.94% |
| JEPA plus another world's model | 67.24% | 32.40% |
| Discovered model alone | 98.34% | 91.81% |
| Basic state only, no JEPA | 65.64% | 31.79% |
| Basic state plus discovered model, no JEPA | 98.49% | 91.90% |

Each score covers 131,072 endpoints. The JEPA did carry some information of its own: +0.78 ± 0.22 within a quarter pixel over the basic state alone.

## Flying to a goal

These flights use the discovered or original model directly, **not the JEPA**.

| | Goal flight, within 1 | Goal flight, within 0.5 |
|---|---:|---:|
| Discovered model | 98.27% | 59.35% |
| Original nine-term model | 89.70% | 48.12% |

## All 16 paired comparisons

▼ marks a result significantly worse for the first-named method, ~ marks inconclusive, and the rest are supported gains.

| | attached − host | attached − old | attached − mismatched | attached − symbolic | attached − linear | attached − nonneural | host − linear | symbolic − old |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Endpoint within 1 | +31.26 ± 0.45 | +30.84 ± 0.42 | +31.14 ± 0.39 | +0.05 ± 0.12 ~ | +32.74 ± 0.38 | −0.11 ± 0.05 ▼ | +1.48 ± 0.18 | – |
| Endpoint within 0.25 | +59.01 ± 0.36 | +54.64 ± 0.28 | +59.18 ± 0.33 | −0.23 ± 0.15 ~ | +59.79 ± 0.48 | −0.33 ± 0.04 ▼ | +0.78 ± 0.22 | – |
| Goal flight, within 1 | – | – | – | – | – | – | – | +8.57 ± 0.82 |
| Goal flight, within 0.5 | – | – | – | – | – | – | – | +11.23 ± 1.12 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 512 worlds |
| Reviewed code | `cfdc1c9900b079d2ef85d2c49812e56d1571fc74` |
| Tests | All 41 passed, none skipped, including CUDA. One test run was shared by 019–023, as requested |
| CPU and CUDA smoke comparison | 325,000 planning costs identical, reference digest matched |
| CPU replay after the run | **All 16 blocks matched.** Every score was identical and the saved model was reproduced exactly, with no use of the allowed tolerances |
| Timing block | 1.55 s, 20.6 worlds per second |
| Time | 31.2 s from the start of smoke, 38 s estimated for the full stage |
| Discovery, JEPA training and readouts, CPU | 14.92 s |
| Planning, CUDA, including transfers | 2.44 s, 9% of the time |
| Simulation, vision and scoring, CPU | 8.19 s |
| All blocks | 25.68 s wall, 25.68 s CPU, 19.9 worlds per second |
| Peak memory | 6 MiB CUDA reserved, 979 MiB host |

The replay ran on the same machine and libraries, so a replay elsewhere is still worthwhile.

## Limits

- This is one small, briefly trained JEPA on synthetic images. A larger or longer-trained one might behave differently.
- The true forces fall mostly within the discovered model's vocabulary, which favors it.
- Everything is simulated, with simple images.
- No correction was made for multiple comparisons.
