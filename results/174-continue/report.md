# 174 · Continuation of the 173 pair: stopped

**Stopped at the pass-7 checkpoint: the save failed its readback check. Not retried.** Pin `d8a134d`, launched with the owner's approval from the verified complete 173 parent (6 passes, 4,048 updates per arm, prefix split).

| | |
|---|---|
| Stage | Pass-boundary save after pass 7 training, growth and scoring |
| Category | Checkpoint readback error (empty `bytes` refused by the safe loader). See Cause |
| Elapsed | 112 s |
| Last verified generation | 7, at group 128 and 4,560 updates per arm. The pass-7 save (4,648 updates) failed verification |
| Peaks | GPU allocator 1.76 GB, host 2.98 GB, combined 7.28 GB, all within limits |
| Parent | 173 generation unchanged (digest verified after the stop) |
| Growth, comparison | Pass 7 computed but not verified. Scores below are provisional |

No weights, logs or private data are published.

## Cause

Pass 7 finished training, growth and scoring. The pass-boundary save then failed its own readback check. The fresh pass-8 census is empty at that point, so `PassBank.state_dict` stores `data` as an empty `bytes` value. torch.save uses pickle protocol 2, which encodes an empty `bytes` as a call to the global `bytes`. The safe loader (`weights_only=True`) refuses that global, so `verify` raised and the guard stopped the job. Mid-pass saves always hold non-empty data, so they verified, and the CPU fixture paused mid-pass, so it never hit this case. The model state itself was sound.

Provisional pass 7 numbers, read from the unverified save (monitoring recordings, development data). No pass-8 update tested the new directions:

| Pass 7 | Reference | Enhanced |
|---|---|---|
| Total loss | 0.638 | 0.603 |
| Image loss | 0.238 | 0.177 |
| Sound loss | 0.726 | 0.698 |
| Caption loss | 0.953 | 0.935 |
| Image match / carry | 80.7% / 81.5% | 80.0% / 83.5% |
| Sound match | 55.6% | 52.9% |

Growth in pass 7: 194 roles admitted, 13 revoked, 92 compounds, depth 5, 362 live. 601 predictor directions added, giving 2,223,248 trainable parameters in the enhanced arm. Noise rule: 1 positive against 20 needed, so no cutoff yet.
