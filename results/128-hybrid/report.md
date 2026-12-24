# 128 · One board designed by a trained observer

**Passed, 6 of 6.** With one board designed by the 127 criterion and completed under every observed constraint, the frozen 102.9M network's motion IoU was 0.995 on both streams. It beat the original large and small 126 models and the untrained geometry design separately on each stream. Exact eight-step paths rose from 363 to 3,215 of 4,096 familiar worlds, and from 0 to 3,198 of 4,096 regional worlds. Two secondary same-board comparisons were inconclusive.

[Protocol](../../binary/HYBRID128.md) · [Request](../../requests/128-hybrid.md) · [Frozen code](https://github.com/trapperl/causal-spectrum/commit/cc2adf123846f9706f81f45b2e6dad01f674d329) · [Score](summary.json)

## Run

| Item | Value |
|---|---|
| Commit | `cc2adf123846f9706f81f45b2e6dad01f674d329` |
| Versions | Python 3.12.3, NumPy 2.3.5, PyTorch 2.16.0+cu132, CUDA 13.2, RTX 4090 |
| Tests | 51 of 51 passed, none skipped |
| Input fingerprint | `ed78d6e8…` matched |
| Tiny FP32 CPU/GPU agreement | max absolute difference 2.5e-7 (spatial), 2.9e-7 (transformer) |
| Exports | The three 126 exports, verified by size and full SHA-256 against the 126 summary. Large `d947194a…`, small `3f6816b4…`, transformer `b0a27073…`. Seeds 126013, 126011, 126012. No weights changed |
| Practice timing | 0.404 s and 0.401 s per 64-world batch, projected 128 s |
| Measured | 25.0 s familiar, 25.4 s regional, 64 s total including tests |
| Peak GPU memory | 1.02 GB allocated, 1.24 GB reserved |
| Peak host memory | 2.27 GB |
| Energy | Not measured |

Held-out roots 22800000 (familiar) and 22800001 (regional), 64 batches of 64 worlds each, evaluated once. The run raised no certificate, readability or replay failure.

## Primary test: motion IoU, hybrid minus each control

| Control | Familiar gain ± SE | Regional gain ± SE |
|---|---:|---:|
| Large, 126 active choice | +0.0435 ± 0.0007 ✓ | +0.2545 ± 0.0012 ✓ |
| Small, 126 active choice | +0.0454 ± 0.0007 ✓ | +0.2348 ± 0.0011 ✓ |
| Geometry (count design, neighbor vote) | +0.0201 ± 0.0005 ✓ | +0.0205 ± 0.0006 ✓ |

All six gains exceed twice the paired standard error. No adjustment for multiple comparisons.

## Exact counts of 4,096 worlds

| Method | Familiar board pairs | Familiar 8-step paths | Familiar exact maps | Regional board pairs | Regional 8-step paths | Regional exact maps |
|---|---:|---:|---:|---:|---:|---:|
| **Hybrid** | 3,733 | 3,215 | 3,056 | 3,718 | 3,198 | 3,006 |
| Large, 126 | 1,439 | 363 | 180 | 0 | 0 | 0 |
| Small, 126 | 1,343 | 301 | 127 | 1 | 0 | 0 |
| Transformer, 126 | 1,254 | 225 | 89 | 0 | 0 | 0 |
| Geometry | 2,336 | 961 | 542 | 2,340 | 919 | 533 |
| Count design, canonical large | 2,789 | 1,571 | 1,144 | 2,765 | 1,525 | 1,128 |
| 126 menu choice, canonical large | 1,478 | 373 | 182 | 1,316 | 274 | 128 |
| 126 menu choice, direct projection | 1,460 | 375 | 190 | 481 | 20 | 3 |

Every constrained completion reproduced all observed boards in every world. The unconstrained 126 models did not: on regional worlds the large model's raw map reproduced them in 902 worlds, small in 2,105 and the transformer in 367. Hybrid, geometry, the count design and the canonical and neighbor decoders on the designed board reached all 4,096 four-step goals in both streams. Others missed some: on regional worlds the raw large probabilities on hybrid's board reached 3,272, direct projection 4,091 and the 126 menu choice with direct projection 4,012. The goal test depends on the trajectory, as in 126.

## Same board, different decoder

On hybrid's board, hybrid minus each alternative, motion IoU:

| Decoder | Familiar | Regional |
|---|---:|---:|
| Untrained neighbor vote | +0.0010 ± 0.0001 ✓ | +0.0012 ± 0.0002 ✓ |
| Raw large probabilities | +0.0000 ± 0.0000, inconclusive | +0.2553 ± 0.0011 ✓ |
| Direct large projection | +0.0000 ± 0.0000, inconclusive | +0.0293 ± 0.0007 ✓ |
| Canonical small | +0.0002 ± 0.0001 ✓ | +0.0001 ± 0.0001, inconclusive |
| Canonical transformer | +0.0003 ± 0.0001 ✓ | +0.0003 ± 0.0001 ✓ |

| Secondary decision | Result |
|---|---|
| Paths beat all three primary controls | yes |
| Learned placement (weighted over count design, same decoder) | yes, +0.0131 and +0.0133 |
| Learned completion (over neighbor vote, same board) | yes |
| Designed board over the 126 menu choice | yes |
| Canonical over direct projection | no, familiar inconclusive |
| Large over small, same board | no, regional inconclusive |
| Large over transformer, same board | yes |

## How much the board settled

Average per world, regional stream (familiar is within 1 link):

| Evidence | Certified links of 288 | Free components | Surviving masks |
|---|---:|---:|---:|
| Four initial observations only | 188.9 | 49.3 | 1.02 |
| Plus large model's 126 menu choice | 217.8 | 35.0 | 1.00 |
| Plus count design | 261.1 | 13.4 | 1.00 |
| Plus hybrid design | 261.1 | 13.4 | 1.00 |

The designed board certified about 72 new links, against about 29 for the best menu question. Almost no world was fully certified (1 familiar world with each design). The rest of each exact map was the model's completion. An exact guessed map is not a certified one.

## What the numbers show

- Most of the gain came from the designed board and the constrained completion, not from the network alone. The untrained neighbor vote on the same board reached 0.994, against hybrid's 0.995.
- The 26-mask family supplied to the solver includes six-row and six-column bands, which matches how the regional stream was generated. The mask was identified in nearly every world, and this is why regional worlds became as easy as familiar ones. Arbitrary boundaries are outside this guarantee.
- The weighted and count designs certified almost the same number of links, yet the weighted board gave 3,215 exact familiar paths against 1,571. Placing grains where the large model was unsure left unknowns it could complete.
- On the hybrid board the three networks finished within 0.0003 motion IoU of each other. Capacity mattered little once the evidence was this strong.
- Each network has one trained initialization. The comparisons are paired across worlds only.
