# 181 · Shared-context factors vs equal-size SVD at rank 992

**Both rank-992 models failed every forecast check. W beat the equal-size SVD on mean TV and KL in both scopes, but there was no preservation win.** Quick check only, status `checked`, no rerun. Metrics: [metrics.json](metrics.json).

## Run

| | |
|---|---|
| Pin | `563d918` |
| Qwen revision | `9216db5` |
| Versions | accelerate 1.12.0, huggingface_hub 0.36.0, numpy 2.3.5, python 3.12.3, safetensors 0.7.0, torch 2.16.0, transformers 4.57.3 |
| Tests | 211 of 211 CPU, 0 skipped; GPU fixtures passed |
| Replays | cached and streamed original replay exact |
| Discovery | 2048 rows; all tables above the σ₉₉₃/σ₁ > 1e-4 cutoff; minimum ratio SVD 0.0002, W 0.0007 |
| Scored | 256 forecasts from 32 fixed starts, FP32 vocabulary read, 180 gate unchanged |
| Storage | 229,572,608 factor bytes per layer per arm; projected 17,805,649,920 tensor bytes, 447,961,088 under 17 GiB. Streamed only; residency not tested |
| Time | 403 s (source verify 62, references 106, 64-layer pairs 190) |
| Peaks | GPU reserved 8.39 GB, host 4.04 GB; disk 65.75 GB combined |

Original, BF16 vs FP32 vocabulary read: top-1 0.988 (3 changes), TV mean 0.009 and max 0.029, KL mean 0.00031.

## Forecasts against the FP32-read original

| Scope | Arm | Vetoes | Top-1 | Mean TV | Max TV | Max excess TV | Mean KL | Perplexity (orig 28.2) | Unseen winners |
|---|---|---|---|---|---|---|---|---|---|
| Final layer | SVD, BF16 factors | 255 / 256 | 0.758 | 0.214 | 0.749 | 0.695 | 0.218 | 36.7 | 59 |
| Final layer | SVD, FP32 factors | 255 / 256 | 0.758 | 0.214 | 0.750 | 0.696 | 0.218 | 36.7 | 59 |
| Final layer | W, BF16 factors | 255 / 256 | 0.766 | 0.207 | 0.733 | 0.679 | 0.207 | 37.5 | 56 |
| Final layer | W, FP32 factors | 255 / 256 | 0.762 | 0.207 | 0.734 | 0.680 | 0.207 | 37.4 | 57 |
| All 64 layers | SVD, BF16 factors | 256 / 256 | 0.012 | 0.975 | 1.000 | 1.000 | 10.768 | 1,034,806.9 | 252 |
| All 64 layers | SVD, FP32 factors | 256 / 256 | 0.012 | 0.974 | 1.000 | 1.000 | 10.783 | 1,076,079.7 | 252 |
| All 64 layers | W, BF16 factors | 256 / 256 | 0.016 | 0.964 | 1.000 | 1.000 | 9.355 | 197,725.8 | 252 |
| All 64 layers | W, FP32 factors | 256 / 256 | 0.016 | 0.964 | 1.000 | 1.000 | 9.337 | 194,576.8 | 252 |

The deployed candidate uses BF16 factors. FP32 factors are a diagnostic. The BF16-storage shift is measured from the FP32-factor model to the BF16-factor model on the same forecasts:

| Scope | Arm | Top-1 | Mean TV | Mean KL |
|---|---|---|---|---|
| Final layer | SVD | 0.992 | 0.003 | 0.00005 |
| Final layer | W | 0.996 | 0.003 | 0.00005 |
| All 64 layers | SVD | 0.883 | 0.061 | 0.03799 |
| All 64 layers | W | 0.949 | 0.045 | 0.01557 |

W gains over SVD (positive = W better): final layer mean TV 0.0071 and mean KL 0.0117; whole model mean TV 0.0102 and mean KL 1.413.

## Grouped relative projection error on discovery (mean over layers)

| Group | SVD BF16 | W BF16 |
|---|---|---|
| down | 0.2848 | 0.2888 |
| gate_up | 0.1833 | 0.1842 |
| out | 0.1358 | 0.1386 |
| qkv | 0.0849 | 0.0863 |

## Reading

- The final layer alone fails 255 of 256 under both arms, so drift accumulated across 64 layers cannot be the only cause.
- W keeps lower mean TV and KL than the equal-size SVD in both scopes, and about 5× lower whole-model perplexity. Final-layer perplexity is slightly worse for W.
- Discovery projection errors average 8–28% per group, with down the largest, and they are nearly equal between the arms. Correction to A127: they are not small. A127 quoted layer 0 only.

Scope: 256 forecasts on fixed synthetic text. No weights, text, identifiers or private state are published.
