# 132 · Five decoders, crossed observation choices

**Failed.** On familiar worlds a decoder did no better with its own question than with the other four decoders' questions: +0.03 ± 0.07 errors per world, and 36 of 120 label assignments were as good as the true one (at most 6 allowed). Transfer worlds passed both tests, with a small self gain of +0.66 ± 0.11 (0.13%) and only the true assignment as good. The replication check passed. The pooling check did not.

[Protocol](../../binary/CROSS132.md) · [Request](../../requests/132-cross.md) · [Frozen code](https://github.com/trapperl/causal-spectrum/commit/833cc00be9692e526fa77c8f3fbb15c3d06d51d8) · [Score](summary.json)

## Run

| Item | Value |
|---|---|
| Commit | `833cc00be9692e526fa77c8f3fbb15c3d06d51d8` |
| Versions | Python 3.12.3, NumPy 2.3.5, PyTorch 2.16.0+cu132, CUDA 13.2, RTX 4090 |
| Tests | 118 of 118 passed (43 for 129, 20 for 130, 24 for 131, 31 for 132), none skipped |
| Fingerprints | Practice `ab72cace…` and table `f8f2d6b9…` matched |
| CPU/GPU agreement | Motion, menu and trajectories exact, zero mismatches. Tiny FP32 networks max absolute difference 1.8e-7 (decoder), 2.4e-7 (ranker) |
| Smoke | 0.107 s per update, 0.160 s per validation, 0.966 s per 32-world evaluation batch (54 policies) |
| Projection | 7,616 s, including 30% and 600 s |
| Total elapsed | 5,338 s (1 h 29 min), one uninterrupted run, no resume |
| Checkpoints | Written on schedule. Final checkpoint and all five exports retained locally |
| Peak GPU memory | 7.18 GB allocated, 7.32 GB reserved |
| Peak host memory | 2.27 GB |
| Evaluation | 468.0 s familiar, 468.2 s transfer |
| GPU utilization | Training mean 95.2–95.4% per decoder (max 97%, 64 samples each). Evaluation mean 82.6% familiar and 84.9% transfer (max 90%, 32 samples each). All from PyTorch's NVML reading inside the job |
| Energy | Not measured |

| Decoder | Seed | Updates × worlds | Training s | Worlds/s | Final loss | Validation accuracy (unknown directions) | Export SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---|
| m1 | 132011 | 8,192 × 64 | 870 | 602.7 | 0.1605 | 0.93054 | `32e8aa89c610fd1e…` |
| m2 | 132012 | 8,192 × 64 | 871 | 602.2 | 0.1602 | 0.93054 | `1e9636e1b9581438…` |
| m3 | 132013 | 8,192 × 64 | 871 | 601.9 | 0.1602 | 0.93052 | `51eb4a7f8530b414…` |
| m4 | 132014 | 8,192 × 64 | 871 | 602.0 | 0.1602 | 0.93056 | `ca7a30da29d76cfc…` |
| m5 | 132015 | 8,192 × 64 | 871 | 602.1 | 0.1604 | 0.93084 | `4d47f66d1e6d9b68…` |

All five fits used the same 524,288 training worlds in the same order. Full model identities are in `summary.json`. Weights stay on the local machine. m1 and m2 ended on the same validation accuracy by coincidence; their curves differ at every earlier check.

Held-out roots 23200000 (familiar) and 23200001 (transfer), 512 batches of 32 worlds, evaluated once. Stream digests `3473be4d…` (familiar) and `f0e30522…` (transfer).

## Primary test

Self gain: for each decoder, mean errors when the other four models chose the question minus errors with its own question, averaged over the five decoders within each world. Supported means the gain exceeds two paired standard errors. Relabeling: of the 120 ways to assign the five decoders to the five designers, count those whose total errors are at most the true diagonal's. At most 6 are allowed.

| Test | Familiar | Transfer |
|---|---|---|
| Self gain, errors per world | +0.034 ± 0.067, inconclusive | +0.661 ± 0.106 ✓ |
| Relative | 0.013% | 0.13% |
| Wins / ties / losses | 4,347 / 7,743 / 4,294 | 6,555 / 3,833 / 5,996 |
| Assignments as good as the true one | **36 of 120** ✗ | 1 of 120 (the true one) ✓ |

| Decision | Result |
|---|---|
| Primary (self gain and relabeling, both streams) | **no**, familiar missed both |
| Replication (each decoder beats its parity control and the table, both streams) | yes, all 20 |
| Pooling (the pooled model designing and completing beats each decoder on its own question, both streams) | no, familiar inconclusive |

## 7 × 7 matrices: mean 16-step errors per world

Rows choose the question, columns complete the map. "pool" is the equal average of the five decoders' probabilities. "table" is the 130 integer table.

**Familiar**

| Designer \ Interpreter | m1 | m2 | m3 | m4 | m5 | table | pool |
|---|---:|---:|---:|---:|---:|---:|---:|
| m1 | **260.46** | 260.73 | 260.69 | 260.47 | 260.61 | 639.14 | 260.25 |
| m2 | 260.47 | **260.50** | 260.16 | 259.82 | 260.30 | 638.90 | 259.73 |
| m3 | 260.56 | 260.49 | **260.29** | 259.92 | 260.44 | 639.02 | 259.90 |
| m4 | 260.84 | 260.85 | 260.81 | **260.67** | 260.82 | 639.17 | 260.34 |
| m5 | 260.67 | 260.58 | 260.49 | 260.38 | **260.44** | 638.98 | 259.80 |
| table | 385.19 | 385.35 | 384.88 | 385.17 | 384.95 | **646.63** | 384.14 |
| pool | 260.78 | 260.74 | 260.51 | 260.44 | 260.40 | 639.31 | **260.02** |

**Transfer**

| Designer \ Interpreter | m1 | m2 | m3 | m4 | m5 | table | pool |
|---|---:|---:|---:|---:|---:|---:|---:|
| m1 | **533.41** | 517.33 | 558.28 | 521.78 | 504.46 | 627.81 | 524.78 |
| m2 | 533.01 | **515.19** | 557.98 | 520.31 | 503.66 | 628.76 | 523.31 |
| m3 | 531.20 | 514.16 | **555.56** | 518.51 | 501.94 | 632.12 | 521.79 |
| m4 | 532.87 | 515.63 | 556.98 | **518.95** | 502.96 | 630.21 | 522.43 |
| m5 | 533.91 | 516.78 | 558.50 | 520.57 | **503.78** | 629.88 | 524.36 |
| table | 660.63 | 658.93 | 686.52 | 657.49 | 639.14 | **578.60** | 658.73 |
| pool | 532.49 | 515.16 | 557.04 | 519.35 | 503.14 | 629.69 | **522.91** |

## Per decoder

Gains are errors per world avoided by each decoder on its own question. Each standard error measures variation across worlds for that one fitted model.

| Decoder | Familiar own errors | Familiar self gain | Familiar vs parity | Familiar vs table | Transfer own errors | Transfer self gain | Transfer vs parity | Transfer vs table |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| m1 | 260.46 | +0.17 ± 0.29 | +159.3 ± 1.3 ✓ | +386.2 ± 2.2 ✓ | 533.41 | −0.67 ± 0.38 | +134.1 ± 1.3 ✓ | +45.2 ± 3.7 ✓ |
| m2 | 260.50 | +0.16 ± 0.28 | +159.0 ± 1.3 ✓ | +386.1 ± 2.2 ✓ | 515.19 | +0.79 ± 0.36 ✓ | +143.0 ± 1.3 ✓ | +63.4 ± 3.5 ✓ |
| m3 | 260.29 | +0.24 ± 0.29 | +159.9 ± 1.3 ✓ | +386.3 ± 2.2 ✓ | 555.56 | +2.37 ± 0.36 ✓ | +133.0 ± 1.3 ✓ | +23.0 ± 3.8 ✓ |
| m4 | 260.67 | −0.52 ± 0.29 | +159.5 ± 1.3 ✓ | +386.0 ± 2.2 ✓ | 518.95 | +1.34 ± 0.36 ✓ | +138.0 ± 1.3 ✓ | +59.6 ± 3.6 ✓ |
| m5 | 260.44 | +0.11 ± 0.29 | +159.7 ± 1.3 ✓ | +386.2 ± 2.2 ✓ | 503.78 | −0.53 ± 0.37 | +138.5 ± 1.3 ✓ | +74.8 ± 3.5 ✓ |
| SD across the five | 0.13 | 0.31 | 0.36 | 0.13 | 19.9 | 1.28 | 3.98 | 19.9 |

The last row is the spread across five starts on one shared training corpus. It is a different quantity from the between-world standard errors above it.

## Pooling and neural–table crossings

Averages over the five decoders within each world. Pooling rows are diagonal errors minus pooled errors, so positive values favor pooling. Crossed rows favor the neural side when positive.

| Comparison | Familiar | Transfer |
|---|---:|---:|
| Pool designs, own decoder completes | −0.10 ± 0.17 | −0.06 ± 0.21 |
| Own design, pool completes | +0.47 ± 0.12 ✓ | +2.05 ± 0.21 ✓ |
| Pool designs and completes | +0.46 ± 0.23, inconclusive | +2.47 ± 0.32 ✓ |
| Placement with table completion, E(T,T) − E(N,T) | +7.6 ± 1.2 ✓ | −51.2 ± 1.3 **adverse** |
| Completion on the table's board, E(T,T) − E(T,N) | +261.5 ± 1.7 ✓ | −81.9 ± 3.7 **adverse** |
| Interaction | +117.0 ± 1.5 ✓ | +186.3 ± 1.6 ✓ |

Using the pooled probabilities to complete the map helped on both streams. Pooling the designs did not. Pooling both was supported on transfer worlds only, so the pooling decision, which required both streams, missed.

## Secondary measures

| Policy | Stream | Mean errors | Exact paths | Exact maps | First-step misses | Direction accuracy | Vertical choices |
|---|---|---:|---:|---:|---:|---:|---:|
| m1–m5, own question | familiar | 260.3–260.7 | 3,991–4,008 | 3,668–3,678 | 8,035–8,084 | 0.9930 | 14,866–15,060 |
| Pool on pool | familiar | 260.0 | 4,008 | 3,679 | 8,049 | 0.9930 | 14,982 |
| Table on table | familiar | 646.6 | 2,968 | 2,758 | 12,130 | 0.9788 | 14,186 |
| Parity controls | familiar | 419.8–420.2 | 1,107–1,126 | 748–779 | 11,580–11,620 | 0.9879 | 14,428–14,475 |
| m1–m5, own question | transfer | 503.8–555.6 | 557–588 | 253–275 | 11,319–11,582 | 0.976–0.980 | 16,384 |
| Pool on pool | transfer | 522.9 | 581 | 270 | 11,395 | 0.9786 | 16,384 |
| Table on table | transfer | 578.6 | 1 | 0 | 14,110 | 0.9832 | 16,373 |
| Parity controls | transfer | 642.2–688.6 | 37–39 | 5–7 | 13,808–13,942 | 0.972–0.976 | 16,384 |

**Overlap.** Any two decoders' questions shared about 138 of 144 measured directions on average (137.7–138.6). Exactly identical boards occurred in 532–621 familiar worlds and 144–192 transfer worlds per pair, out of 16,384.

**Global versus varying pairing, familiar stream.** Global pairing (4,109 worlds): diagonal 9.5–9.7 errors, self gain −0.001 ± 0.017, 61 of 120 assignments as good. Varying pairing (12,275 worlds): diagonal 344.2–344.7, self gain +0.046 ± 0.090, 41 of 120. All transfer worlds have varying pairing.

## What the numbers show

- The five decoders were nearly interchangeable on familiar worlds (own errors within 0.4 of each other) and chose almost the same boards. With about 138 of 144 directions shared, there was little room for a decoder to benefit from its own question.
- On transfer worlds the decoders diverged sharply: own errors ranged from 504 to 556. Which decoder completes the map mattered far more than which one chose the question. Every column in the transfer matrix is nearly constant down the neural rows.
- The transfer self gain passed but is small: 0.13%, about 0.7 errors per world. It is positive for three decoders and negative for two.
- Averaging the five decoders' probabilities completed maps slightly better than each decoder alone (+0.47 familiar, +2.05 transfer, as diagonal minus pool).
- The table again did better on its own board than with a neural board on transfer worlds, and completed its own board better than the neural decoders did. The positive interaction on both streams repeats 131's finding.
- Every decoder beat its parity control and the table on both streams. Five starts on one shared corpus show a seed spread of 0.13 errors on familiar worlds and 19.9 on transfer. This is not the same as variation between independent training corpora.
