# 182 · What can literal block reuse save?

[Review and design](../../../desk/182.md) · [Counter](blocks.py) · [Raw reader](scan.py) · [Entropy](entropy.py) · [CPU tests](check.py)

This CPU-only check measures a necessary condition for a specific representation of the existing Qwen3-32B weights. No model is run or changed. No compressed checkpoint, decoded text or weight-derived fingerprint file is produced.

## Scope of the bound

Consider a disjoint choice of aligned 32-word runs, aligned 128-word runs and full vectors along rows or columns of any weight matrix. Choose either orientation separately for each occurrence. A block may reference a literal representative of the same length with an arbitrary permutation and arbitrary sign flips. Every distinct representative is stored independently at 16 bits per word. Norms and other uncovered weights are literal. Give the transformations, dictionary indices, alignment and all other metadata zero cost.

For each length L, pool all occurrences across both orientations and all matrices, including embedding and vocabulary readout. If N occurrences give D distinct invariant keys, any proposed dictionary can omit at most N − D occurrences of that length. Each key class of size m can save at most m − 1 literals, even when only part of the class is selected. Collisions only merge classes and increase this allowance. Summing 2L(N − D) over lengths can overcount because blocks overlap. Cap the saving at the matrix byte count and subtract it from total original bytes. This gives a **lower bound on required bytes** for the stated family.

A strict excess over 17 GiB rules out this family at that target. Anything smaller or equal is inconclusive. All matches are possible repeats, including accidental collisions. The scan cannot rule out further compression of literals, nonaligned or different-length blocks, shared storage between representatives, arithmetic generators, other structural encodings or forecast-preserving changes to the weights.

## CPU implementation

1. Validate the chain of immutable source and prior checked receipts. Re-verify all source hashes and BF16 tensor metadata. Open the verified local shards on CPU in row batches of at most 8,388,608 weights. Preserve the raw 16 bits including the sign of zero.
2. For every full vector, normalize the sign to the first entry and take a position-weighted sum modulo 2⁶⁴. Accumulate columns across slices using the same first sign and absolute position. The ordered count is a diagnostic. It adds no further credit to the flexible bound.
3. For the more permissive family, sum a fixed lookup value per magnitude modulo 2⁶⁴. The sum is insensitive to permutations and independent sign flips. The seed is 182. Compute 32-word sums along both axes and combine those sums for 128-word and whole-vector keys. Whole vectors keep 64 bits. Chunks use the low 40 bits. Eight bits select one of 256 buckets, so each entry costs four bytes in its bucket. Sort each bucket separately, globally across tensors. If a bucket exceeds 2²⁶ entries, charge every excess occurrence as a potential repeat and report the untracked count.
4. Compare the global ceiling on savings with the target. Store only aggregate results and private per-tensor entropy summaries. There is no per-weight Python loop or disk spill.

| Counting storage | Bytes |
|---|---:|
| 2,559,488,000 aligned chunk entries | 10,237,952,000 |
| Page tails, upper bound | 134,217,728 |
| Ordered and flexible full-vector keys | 139,243,520 |
| Largest bucket sort input | 268,435,456 |
| Main arrays, upper bound | 10,779,848,704 |

This accounting excludes the reader, temporary arrays and interpreter. Preflight reserves a further 4 GiB of headroom in the size check. The job enforces the 16 GiB host RSS limit, a shared 100 GB disk ceiling and the remaining shared clock. GPU visibility must be explicitly disabled.

## Entropy is a separate comparison

For each tensor histogram the joint BF16 word and the sign, exponent and fraction fields. Report the empirical joint zero-order rate, each marginal rate and their sum. Weight tensor rates by parameter count. The ideal bytes omit tables, packing and headers. A repeated high-entropy row can have a short structural encoding. Neither histogram figure is a general lossless floor. The decision above uses only the literal reuse bound.
