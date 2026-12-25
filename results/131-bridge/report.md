# 131 · The frozen 129 decoder with the 130 forest optimizer

**Passed, 8 of 8.** Letting the frozen 129 decoder choose any guaranteed-readable placement cut 16-step forecast errors against the variance menu, the 129 ranker, the matched parity optimizer and the 130 integer system, on both familiar and transfer worlds. Every reduction exceeded 1%. The smallest was 19.8%, against the 130 table on transfer worlds. No weights were changed.

[Protocol](../../binary/BRIDGE131.md) · [Request](../../requests/131-bridge.md) · [Frozen code](https://github.com/trapperl/causal-spectrum/commit/6d6f9485a5923727379f19c606d247855a91cd59) · [Score](summary.json)

## Run

| Item | Value |
|---|---|
| Commit | `6d6f9485a5923727379f19c606d247855a91cd59` |
| Versions | Python 3.12.3, NumPy 2.3.5, PyTorch 2.16.0+cu132, CUDA 13.2, RTX 4090 |
| Tests | 87 of 87 passed (43 for 129, 20 for 130, 24 for 131), none skipped |
| Exports | 129 decoder `4d41ff4bbe11d27c…` and ranker `6406901d11c25ba6…`, verified by size and full SHA-256 against the 129 summary, with the ranker's decoder dependency checked. Table `f8f2d6b9cde00713…` verified |
| Input fingerprint | `1e1a6ac4…` matched |
| CPU/GPU agreement | Motion, menu and trajectories exact, zero mismatches. Tiny FP32 networks max absolute difference 1.8e-7 (decoder), 2.4e-7 (ranker) |
| Practice timing | 0.342 s per 32-world batch on both practice streams, projected 516 s |
| Measured | 172.0 s familiar, 172.5 s transfer, 358 s total including tests |
| Peak GPU memory | 0.73 GB allocated, 0.90 GB reserved |
| Peak host memory | 1.58 GB |
| GPU utilization | Mean 82% (familiar) and 83% (transfer), max 87%, 32 samples per stream from PyTorch's NVML reading inside the job |
| Energy | Not measured |

Held-out roots 23100000 (familiar) and 23100001 (transfer), 512 batches of 32 worlds each, evaluated once. Stream digests `c9c62e79…` (familiar) and `02e180c6…` (transfer). The run raised no certificate, readability, score-dominance or parity failure.

## Primary test: 16-step cell errors avoided by hybrid

16,384 worlds per stream. Gain = control errors minus hybrid errors, per world. Supported means the gain exceeds two paired standard errors. No adjustment for multiple comparisons.

| Control | Familiar gain ± SE | Relative | Wins / ties / losses | Transfer gain ± SE | Relative | Wins / ties / losses |
|---|---:|---:|---|---:|---:|---|
| Variance menu (129) | +162.4 ± 1.3 ✓ | 38.5% | 13,421 / 1,210 / 1,753 | +145.6 ± 1.3 ✓ | 24.1% | 13,228 / 145 / 3,011 |
| Learned ranker (129) | +158.9 ± 1.3 ✓ | 38.0% | 13,277 / 1,276 / 1,831 | +147.6 ± 1.3 ✓ | 24.3% | 13,306 / 135 / 2,943 |
| Parity optimizer | +162.4 ± 1.3 ✓ | 38.5% | 13,421 / 1,210 / 1,753 | +145.6 ± 1.3 ✓ | 24.1% | 13,228 / 145 / 3,011 |
| 130 integer table | +384.6 ± 2.2 ✓ | 59.8% | 13,099 / 3,013 / 272 | +113.8 ± 3.3 ✓ | 19.8% | 11,255 / 27 / 5,102 |

| Decision | Result |
|---|---|
| All eight reductions supported (overall) | **yes** |
| All eight at least 1% | yes |
| Fixed vertical: forest over parity | yes, +164.6 ± 1.3 familiar, +145.6 ± 1.3 transfer |

The variance-menu and parity arms produced identical error totals on both streams.

## Secondary measures

| Policy | Stream | Mean errors (16 steps) | Last-step errors | Exact paths | Exact maps | Worlds with a first-step miss | Wrong directions per world | Vertical choices | Same board and command as hybrid |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Hybrid** | familiar | 259.0 | 27.2 | 4,054 | 3,744 | 8,061 | 8.03 | 14,451 | 16,384 |
| Vertical forest | familiar | 260.0 | 27.3 | 3,896 | 3,540 | 8,112 | 8.06 | 16,384 | 14,451 |
| Table board, decoder completes | familiar | 383.8 | 39.0 | 3,261 | 3,065 | 10,165 | 12.65 | 14,150 | 0 |
| Learned ranker | familiar | 418.0 | 42.4 | 1,251 | 803 | 11,544 | 13.93 | 14,257 | 0 |
| Variance menu | familiar | 421.4 | 42.7 | 1,190 | 801 | 11,567 | 14.00 | 14,390 | 0 |
| Parity | familiar | 421.4 | 42.7 | 1,190 | 801 | 11,567 | 14.00 | 14,390 | 0 |
| Vertical parity | familiar | 424.6 | 43.1 | 996 | 640 | 11,708 | 14.11 | 16,384 | 0 |
| Hybrid board, table completes | familiar | 633.8 | 59.4 | 3,602 | 3,455 | 11,652 | 23.89 | 14,451 | 16,384 |
| 130 table | familiar | 643.6 | 60.2 | 3,026 | 2,811 | 12,091 | 24.34 | 14,150 | 0 |
| **Hybrid** | transfer | 459.8 | 43.5 | 631 | 303 | 10,969 | 19.92 | 16,384 | 16,384 |
| Vertical forest | transfer | 459.8 | 43.5 | 631 | 303 | 10,969 | 19.92 | 16,384 | 16,384 |
| 130 table | transfer | 573.6 | 57.6 | 1 | 0 | 13,966 | 19.17 | 16,375 | 0 |
| Table board, decoder completes | transfer | 591.2 | 55.1 | 113 | 27 | 13,120 | 26.48 | 16,375 | 0 |
| Parity | transfer | 605.4 | 57.2 | 60 | 15 | 13,776 | 25.06 | 16,383 | 0 |
| Variance menu | transfer | 605.4 | 57.2 | 60 | 15 | 13,776 | 25.06 | 16,383 | 0 |
| Vertical parity | transfer | 605.4 | 57.2 | 60 | 15 | 13,775 | 25.06 | 16,384 | 0 |
| Learned ranker | transfer | 607.4 | 57.3 | 58 | 14 | 13,785 | 25.43 | 16,377 | 0 |
| Hybrid board, table completes | transfer | 628.4 | 62.2 | 1 | 0 | 14,225 | 21.50 | 16,384 | 16,384 |

Each world has 9,216 cell comparisons over 16 steps. Every question measured exactly 144 new directions.

### Global versus varying pairing, familiar stream

| Policy | Global pairing (4,189 worlds) | Varying pairing (12,195 worlds) |
|---|---:|---:|
| Hybrid | 9.5 | 344.8 |
| Vertical forest | 13.3 | 344.8 |
| Hybrid board, table completes | 13.3 | 847.0 |
| Table board, decoder completes | 23.6 | 507.5 |
| 130 table | 29.3 | 854.6 |
| Learned ranker | 115.4 | 521.9 |
| Variance menu and parity | 118.7 | 525.4 |
| Vertical parity | 131.2 | 525.4 |

All transfer worlds have varying pairing, so the transfer table above is already that group.

### Crossed forest comparisons

E(board chooser, completer), with N the 129 decoder and T the 130 table. Positive gains favor the neural side.

| Comparison | Familiar | Transfer |
|---|---:|---:|
| Placement with table completion, E(T,T) − E(N,T) | +9.8 ± 1.2 ✓ | −54.7 ± 1.4 **adverse** |
| Completion on the table's board, E(T,T) − E(T,N) | +259.8 ± 1.8 ✓ | −17.6 ± 3.2 **adverse** |
| Interaction, [E(T,N) − E(N,N)] − [E(T,T) − E(N,T)] | +115.0 ± 1.5 ✓ | +186.1 ± 1.7 ✓ |

On transfer worlds the table did better with its own board than with the decoder's, and it completed its own board better than the decoder did. The positive interaction on both streams means neural placement pays off far more when the neural decoder also completes the map.

## What the numbers show

- The gain came from widening the allowed placements, not from choosing the axis. Hybrid chose vertical in every transfer world and in 14,451 familiar worlds. Forcing vertical with the full forest rule matched hybrid exactly on transfer worlds and was within 1.0 error per world on familiar worlds. Forcing vertical with the parity rule lost about 146–165 errors.
- The 129 menu policies, including the trained ranker, were no better than the parity optimizer. All three are limited to placements of a single parity on each line.
- On familiar worlds with a global pairing, hybrid averaged 9.5 errors per world over 16 steps. Worlds with a varying pairing were much harder, at 345.
- The 130 integer table is a weak completer on familiar worlds but competitive on transfer, where it had fewer wrong directions per world (19.2) than hybrid (19.9). It still made more forecast errors (573.6 against 459.8), so which directions are wrong mattered as well as how many.
- One set of fitted weights for each model. Variability between training runs is not measured.
