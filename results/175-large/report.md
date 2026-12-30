# 175 · Large paired JEPA on AVCaps: stopped

**Stopped about 7 minutes into the first round. Not retried.** Pin `5e7f006`, batch 32, launched with the owner's approval. A data-validation check rejected a recording whose resampled audio ran a few samples past its window. The models are sound, and the last verified generation is kept.

| | |
|---|---|
| Stage | Training, round 0, after the first full group |
| Category | `ValueError` at `data175.py:44`, raised from the output-length check at `data175.py:154` |
| Last verified generation | Round 0, group 1, 536 updates per arm (512 calibration + 24), snapshot 1.355 GB |
| Elapsed | About 7 min. The first-round projection was about 42 min |
| Peaks | GPU reserved 3.03 GB, host 4.38 GB, within limits |
| Comparison | None yet. No round completed |

## Cause

A read-only decode scan of all 1,600 manifest rows, run locally after the stop, found **5 recordings (4 training, 1 development)** where FFmpeg's 16 kHz audio output exceeds `ticks × 2000` samples by 1 to 205 samples. That is under 0.04%, from resampler rounding at the `-t` boundary. Video frame counts are exact for all 1,600. `_decode` rejects any excess, but the following line already trims to the shorter stream. The other 1,595 recordings decode and pass every check.

**Fix (Astra's code):** in `_decode`, stop rejecting audio beyond `ticks × SAMPLES × 2`, or cap the audio at that length, and trim as already done. Keep the existing `minimum <= n` check. Add a fixture with a few surplus samples.

No weights, logs, IDs or private data are published.
