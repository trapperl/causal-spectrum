# 181 · Shared computations at the 17 GiB tensor budget

[Design, derivation and review](../../../desk/181.md) · [CPU reference](shared.py) · [Paired fit](fit.py) · [Execution](engine.py) · [Decision](quick.py)

180 left just 1,536 of the 25,600 gated units in each layer at its smallest endpoint. All 96 fresh forecasts failed. This check keeps all units and attention heads and replaces the linear maps with two smaller BF16 matrices each. No training or change to the 180 forecast rule.

## What is shared

| Original maps | Common input | Stacked shape |
|---|---|---|
| Q, K, V | Normalized layer input | 10,240 × 5,120 |
| Attention output | Attended heads | 5,120 × 8,192 |
| Gate, up | Normalized post-attention state | 51,200 × 5,120 |
| Down | Gated product | 5,120 × 25,600 |

For weight A and original discovery states X as rows, form Y = AXᵀ in FP32 with TF32 disabled. For the walk, r and c are the row and column sums of |Y|. Let B = D_r⁻¹ᐟ² Y D_c⁻¹ᐟ². This is the signed part of the normalized positive/negative context table. The control sets both diagonal scalings to identity. In either case take the first 992 left singular vectors U of B, form L = D_r¹ᐟ² U and R = Uᵀ D_r⁻¹ᐟ² A, and run R then L. The optimal discarded energy concerns the chosen discovery metric only. Ordinary SVD and W have different local objectives.

Compute the smaller Gram matrix and its eigensystem in FP64. When it lives on contexts, recover left vectors as BV divided by the corresponding singular values. Require nonempty masses and σ₉₉₃ > 0.0001 σ₁ for both methods at every group. A support stop is inconclusive. Compare each projection separately using relative Frobenius error against its own unscaled FP32 output on original discovery inputs. The stored BF16 path rounds both factors and the intermediate. The FP32 diagnostic retains unrounded factors and intermediate, then restores BF16 at the original projection boundary. Norms, attention, gating and residuals use the original decoder arithmetic.

The program measures both physical BF16 factors per group. Each layer contributes 229,572,608 bytes per arm. Across 64 layers the factors cost 14,692,646,912 bytes and the unchanged tensors cost 3,113,003,008 bytes. The prospective total is 17,805,649,920 bytes. The quick test streams layers with a cached last-layer pair. It cannot establish resident fit or generation quality.

## Two traversals

1. [Fixed text](contexts.py) gives 128 discovery starts × 16 prefixes and 32 other starts × 8 next-token forecasts. Scoring begins after four tokens. Check the splits against each other, older starts and eight reserved starts. The unedited model processes discovery separately from the base and 16 right-padded evaluation layouts. Cache the original final-layer inputs. Require exact replay of both vocabulary reads. Fit both methods on discovery, freeze and score the final-layer changes. Save these results before the broad diagnostic.
2. Stream the original model again. For each layer the original discovery trajectory alone supplies fitting inputs. Freeze the pair, advance each of four separate evaluation trajectories on its own activations and release the layer. Reuse the cached pair at the final layer after checking its original discovery and evaluation inputs exactly. Check the full original replay under both reads again. Compute whole-model scores only after all layers are fixed. Neither the local verdict nor any evaluation row selects a fit.

## Reading the result

The primary comparison uses the [180 FP32 read and gate](../qwen180/README.md). Each prefix must stay within its original TV radius and keep an observed winner. The four rows in each of `final` and `whole` combine method (`walk`, `svd`) and factor execution (`bf16`, `fp32`). The decision uses BF16 factors. `walk_win` also requires lower mean TV and KL than equal-size SVD. A favorable difference with any veto cannot establish preservation. The whole-model result is diagnostic only.

- `historical_read` compares each candidate with the original under the BF16 vocabulary read.
- `storage_shift` compares FP32 factor execution with the stored BF16 path under the primary FP32 vocabulary read.
- `original_read_shift` isolates the change of readout on the unedited model.
- `run.json` contains private evaluation tapes and every conflict mask for future replay. Only the aggregate `run-metrics.json` may inform public reports.

The [guard](guard.py) validates the read-only download and both prior checked receipts. The [entry point](job.py) has one quick mode with a wall clock, no resumption and no export. Only a separate pinned request can start this job.
