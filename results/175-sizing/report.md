# 175 · Sizing the larger pair on synthetic packets

**Complete. All three sizes fit easily. Batch 32 is fastest, with large headroom.** Pin `f838f74`, one RTX 4090, run in sequence with the owner's approval. Synthetic packets only, two paired updates per size, no checkpoint kept. The whole sequence took 18 s.

| | |
|---|---|
| Trainable parameters | 51,942,112 reference, 51,942,496 enhanced |
| Per arm, FP32 | weights 208 MB, gradients 208 MB, AdamW 416 MB, EMA 35 MB, enhanced anchor 35 MB |
| Serialized pair | 1.36 GB. Projected snapshot with evidence: 1.52 GB, inside the 1.61 GB slot |
| Limits | 18 GiB allocator, 12 GiB worker RSS, 22 GB files. Device telemetry was unavailable, so the guard charged the full allocator cap |
| Versions | Python 3.12.3, NumPy 2.3.5, PyTorch 2.16.0+cu132 |

| Batch | GPU peak alloc / reserved (GiB) | Host peak (GiB) | Step 2, reference (s) | Step 2, enhanced (s) | Synthetic windows/s, pair |
|---|---|---|---|---|---|
| 8 | 1.90 / 2.10 | 3.52 | 0.068 | 0.205 | 29 |
| 16 | 2.14 / 2.28 | 3.59 | 0.072 | 0.204 | 58 |
| 32 | 2.62 / 2.71 | 3.58 | 0.080 | 0.231 | 103 |

- **Throughput rises almost linearly with batch size.** The enhanced arm's mathematical terms cost about 0.2 s per step whatever the batch size, so larger batches spread that cost.
- **At batch 32, GPU memory peaks under 3 GiB of the 18 GiB allowed.** There is room for a larger model or batch.
- **These are synthetic training rates only.** They exclude video decoding, discovery, publication and scoring. Decode throughput gets measured on the real-data pin.
- **Rough schedule at batch 32:** 3,600 paired updates per round take about 19 minutes of pure training, so roughly 15–20 rounds fit in 7½ hours before decoding and growth costs.

No weights, logs, paths or private data are published.
