# How much does binary retrieval cost?

[Timing code](carry_cost.py) · [062 study](CARRY-HIDDEN.md) · [Batch plan](CARRY.md)

Causal Spectrum currently has two experimental paths. Each answers a different computational question.

- In [060](SCALING-RESULTS.md) and [061](CARRY-TRANSFER.md), the learner fits a sparse acceleration equation from motion. A second fit models how its coefficients depend on rod lengths. A trajectory optimizer uses that equation to plan a swing, then feedback corrects the motor command at every step. Fitting and planning use floating-point matrix operations. Ranking the permitted commands uses integer costs.
- In [062](CARRY-HIDDEN.md) and [063](CARRY-ACTIVE.md), a memory associates measured responses with five properties of each training body. Thresholding yields 48 bits per pulse. A nearest-neighbor search retrieves similar examples. Averaging their numerical labels gives estimates for the new body. In 063 a local prediction test selects further measurements. This path estimates properties. It does not yet feed the swing controller.

## Timing the same retrieval three ways

The [diagnostic](carry_cost.py) uses a separate 4,096-body development library and four fixed observations per target. It runs independently of all scoring. We compare exact retrieval implementations using the same responses, median thresholds, training order, neighbor count, weighting rule and tie handling. Before timing, require **every integer cost** to match the reference. All three routes must therefore produce identical neighbor selections.

| Method | How it matches | Size of four stored response keys per training body |
|---|---|---:|
| Current | 192 byte-sized bits expanded into 64-bit integers for squared distances | 192 bytes |
| Signed matrix multiply | Map bits to ±1. Hamming distance is half of 192 minus half of the dot product. Use float32. | 768 bytes |
| Packed | Pack each pulse in a 64-bit word, XOR and count the differing bits | 32 bytes |

These sizes exclude shared labels, metadata, work buffers and code. The actual experiment keeps both encodings for comparisons. The CPU packed implementation uses NumPy bit counts. The GPU variant uses PyTorch integer shifts, masks and sums. It makes several tensor operations per comparison batch, so a single fused kernel could have different costs. The matrix and packed implementations precompute the stored keys. The scored reference still converts and transfers its library in chunks. Timings compare implementations including those differences.

For a separate speed and accuracy comparison, fit one linear map from 192 binary readings plus an intercept to the five labels. Use ridge penalty 1 with the intercept exempt and clip outputs to the known ranges. This model makes **different predictions**. Report joint identification and forecast counts alongside timing. Its results apply to this small dense baseline.

## Measurement

Use one CPU thread for BLAS and OpenMP. On CPU run from the repository root.

~~~sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python binary/carry_cost.py
~~~

For the 4090 use the command in the 062 request under the shared lock. The script uses development base 15,019,890. For batches of one and 128 targets, warm each method, then take the median of seven timed predictions, rotating method order. The single-target example overlaps the batch. Time from noisy measurements in host memory through encoding, search and label estimation or linear prediction. Include transfers and synchronize CUDA when enabled. The packed CPU control stays on the host. Exclude simulation, training, library preparation and evaluation. The fixed four-pulse query is available together. These timings do not describe 063's sequential decisions, 061's optimizer, electricity consumption or end-to-end training. One development batch is too small to establish comparative accuracy.
