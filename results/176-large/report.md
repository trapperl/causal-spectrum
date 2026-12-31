# 176 · Large paired JEPA, partial report

**Stopped at 3 h 9 min, after 9 complete rounds, when the runner session ended. The model and code did not fail.** Generation 27 is preserved and was not resumed ([A94](../../desk/176.md#a94--preserve-generation-27)). All numbers come from the saved metadata. Metrics: [metrics.json](metrics.json).

## Run

| | |
|---|---|
| Pin | `41a2273` |
| Versions | Python 3.12.3, torch 2.16.0+cu132, CUDA 13.2, NumPy 2.3.5 |
| File ceiling | 23 GB (owner-approved for 176) |
| Decode scan | 1,600 of 1,600 recordings passed |
| Split | 1,200 training, 400 development |
| Batch | 32, about 52M trainable parameters per arm |
| Committed state | generation 27, epoch 9, group 0, save reason `round`, 9 curve rows numbered 1–9, 32,912 updates per arm |
| Reconciliation | 32,912 = 512 calibration + 9 × 3,600, so rounds 0–8 are complete and the save sits at the start of round index 9. The A92 note saying 8 rounds was wrong: there are 9 |
| Elapsed | 11,344 s |
| Saves | last 1.362 GB; range 1.355–1.453 GB |
| Reload check | CPU load with `weights_only=True` succeeded; SHA-256 matches the saved digest |
| Peaks | GPU reserved 3.04 GB, host 4.36 GB |
| Throughput | 3.40–4.45 paired steps/s; 126–147 decoded windows/s; decode wait 6–87 s per round |
| Stop | stage train, category external process end, no error line, no retry |

## Development, enhanced / reference

Lower loss is better. Match is the within-recording assignment at eight ticks (one second); carry is the repeat-last baseline on the same task.

| Round | Updates | Total | Image | Sound | Captions | Train objective |
|---|---|---|---|---|---|---|
| 1 | 4,112 | 0.598 / 0.604 | 0.152 / 0.165 | 0.847 / 0.811 | 0.794 / 0.838 | 0.635 / 0.705 |
| 2 | 7,712 | 0.596 / 0.597 | 0.165 / 0.176 | 0.764 / 0.783 | 0.860 / 0.833 | 0.635 / 0.673 |
| 3 | 11,312 | 0.602 / 0.591 | 0.158 / 0.154 | 0.728 / 0.769 | 0.921 / 0.853 | 0.651 / 0.685 |
| 4 | 14,912 | 0.594 / 0.615 | 0.160 / 0.158 | 0.673 / 0.807 | 0.952 / 0.881 | 0.651 / 0.674 |
| 5 | 18,512 | 0.574 / 0.602 | 0.166 / 0.152 | 0.652 / 0.783 | 0.905 / 0.871 | 0.644 / 0.650 |
| 6 | 22,112 | 0.562 / 0.614 | 0.170 / 0.162 | 0.681 / 0.798 | 0.837 / 0.883 | 0.638 / 0.672 |
| 7 | 25,712 | 0.586 / 0.622 | 0.170 / 0.154 | 0.674 / 0.804 | 0.915 / 0.908 | 0.642 / 0.677 |
| 8 | 29,312 | 0.588 / 0.626 | 0.174 / 0.155 | 0.684 / 0.819 | 0.908 / 0.905 | 0.638 / 0.674 |
| 9 | 32,912 | 0.589 / 0.628 | 0.176 / 0.161 | 0.636 / 0.784 | 0.956 / 0.940 | 0.640 / 0.677 |

| Round | Image match / carry, enh | Image match / carry, ref | Sound match / carry, enh | Sound match / carry, ref |
|---|---|---|---|---|
| 1 | 0.800 / 0.812 | 0.795 / 0.810 | 0.461 / 0.451 | 0.501 / 0.516 |
| 2 | 0.740 / 0.757 | 0.812 / 0.823 | 0.464 / 0.519 | 0.479 / 0.544 |
| 3 | 0.748 / 0.752 | 0.807 / 0.810 | 0.486 / 0.536 | 0.479 / 0.491 |
| 4 | 0.757 / 0.760 | 0.833 / 0.833 | 0.454 / 0.494 | 0.486 / 0.516 |
| 5 | 0.757 / 0.770 | 0.825 / 0.845 | 0.471 / 0.494 | 0.529 / 0.459 |
| 6 | 0.750 / 0.772 | 0.830 / 0.835 | 0.494 / 0.519 | 0.509 / 0.449 |
| 7 | 0.743 / 0.770 | 0.830 / 0.833 | 0.499 / 0.546 | 0.499 / 0.479 |
| 8 | 0.752 / 0.770 | 0.840 / 0.850 | 0.506 / 0.489 | 0.491 / 0.564 |
| 9 | 0.772 / 0.762 | 0.840 / 0.835 | 0.476 / 0.554 | 0.484 / 0.484 |

## Growth, enhanced arm

| Round | Live roles | Live vectors | Unfunded | Compounds | Depth | Compound reads | Reads with learned parent | Previous new vectors | Received gradient | Became nonzero |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 127 | 176 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| 2 | 316 | 593 | 0 | 77 | 2 | 0 | 0 | 176 | 176 | 176 |
| 3 | 499 | 949 | 0 | 100 | 3 | 2,217,600 | 2,217,600 | 417 | 417 | 417 |
| 4 | 701 | 1,351 | 0 | 108 | 4 | 5,097,600 | 5,097,600 | 356 | 356 | 356 |
| 5 | 944 | 1,722 | 0 | 115 | 5 | 8,208,000 | 8,208,000 | 402 | 402 | 402 |
| 6 | 1,161 | 2,048 | 151 | 116 | 6 | 11,520,000 | 11,520,000 | 371 | 371 | 371 |
| 7 | 1,402 | 2,048 | 525 | 117 | 7 | 14,860,800 | 14,860,800 | 326 | 326 | 326 |
| 8 | 1,577 | 2,048 | 704 | 85 | 8 | 18,230,400 | 18,230,400 | 0 | 0 | 0 |
| 9 | 1,733 | 2,048 | 1,005 | 112 | 9 | 20,678,400 | 20,678,400 | 0 | 0 | 0 |

## First vs last round

- **Total:** enhanced 0.598 → 0.589, reference 0.604 → 0.628. Enhanced has led since round 4.
- **Sound:** enhanced 0.847 → 0.636, reference 0.811 → 0.784. This is the largest gap.
- **Image:** enhanced 0.152 → 0.176, reference 0.165 → 0.161. Reference is ahead on loss. At round 9 both arms match only slightly above carry: reference 0.840 vs 0.835, enhanced 0.772 vs 0.762.
- **Captions:** enhanced 0.794 → 0.956, reference 0.838 → 0.940. Both rise.
- **Training objective vs development:** the training objective is about flat for enhanced (0.635 → 0.640) and falls slightly for reference (0.705 → 0.677), while development image and caption losses rise in both. This metadata does not establish the cause.
- **Growth directions:** every vector added in rounds 1–6 received a gradient and became nonzero in the following round (rounds 2–7). Rounds 8–9 show 0 because nothing new was added: the 2,048-vector readout budget (32 MiB at 16 KiB per vector) filled in round 6, leaving 1,005 admitted roles without a vector by round 9. An earlier version of this bullet wrongly said the directions were never trained ([A138](../../desk/183.md#a138-proposal--claude-code)).

Scope: partial. No per-source data, identities, filenames, digests or weights are published.
